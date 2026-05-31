"""数学表达式解析与求值模块"""

import numpy as np
import sympy as sp
import numexpr as ne
from typing import Dict, Any, Union, List, Optional


class ExpressionParser:
    """数学表达式解析器"""

    def __init__(self):
        self._symbols: Dict[str, sp.Symbol] = {}
        self._constants = {
            'pi': np.pi,
            'e': np.e,
            'inf': np.inf,
            'nan': np.nan,
        }
        self._functions = {
            'sin': np.sin,
            'cos': np.cos,
            'tan': np.tan,
            'asin': np.arcsin,
            'acos': np.arccos,
            'atan': np.arctan,
            'atan2': np.arctan2,
            'sinh': np.sinh,
            'cosh': np.cosh,
            'tanh': np.tanh,
            'exp': np.exp,
            'log': np.log,
            'log10': np.log10,
            'log2': np.log2,
            'sqrt': np.sqrt,
            'abs': np.abs,
            'sign': np.sign,
            'floor': np.floor,
            'ceil': np.ceil,
            'round': np.round,
            'min': np.minimum,
            'max': np.maximum,
            'pow': np.power,
            'mod': np.mod,
        }

    def parse(self, expression: str) -> sp.Expr:
        """解析表达式为SymPy表达式"""
        return sp.sympify(expression, locals=self._symbols)

    def evaluate(
        self,
        expression: str,
        variables: Optional[Dict[str, Any]] = None,
        use_numexpr: bool = True
    ) -> Any:
        """求值表达式"""
        if variables is None:
            variables = {}

        local_vars = {**self._constants, **variables}

        if use_numexpr and self._can_use_numexpr(expression):
            try:
                return ne.evaluate(expression, local_dict=local_vars)
            except Exception:
                pass

        sym_expr = self.parse(expression)
        return float(sym_expr.subs(variables).evalf())

    def evaluate_array(
        self,
        expression: str,
        variable_arrays: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """对数组变量求值表达式"""
        local_vars = {**self._constants, **variable_arrays}
        try:
            return ne.evaluate(expression, local_dict=local_vars)
        except Exception:
            sym_expr = self.parse(expression)
            f = sp.lambdify(list(variable_arrays.keys()), sym_expr, modules=['numpy'])
            return f(**variable_arrays)

    def differentiate(self, expression: str, variable: str) -> str:
        """求导"""
        sym_expr = self.parse(expression)
        if variable not in self._symbols:
            self._symbols[variable] = sp.Symbol(variable)
        derivative = sp.diff(sym_expr, self._symbols[variable])
        return str(derivative)

    def integrate(self, expression: str, variable: str) -> str:
        """符号积分"""
        sym_expr = self.parse(expression)
        if variable not in self._symbols:
            self._symbols[variable] = sp.Symbol(variable)
        integral = sp.integrate(sym_expr, self._symbols[variable])
        return str(integral)

    def simplify(self, expression: str) -> str:
        """简化表达式"""
        sym_expr = self.parse(expression)
        return str(sp.simplify(sym_expr))

    def _can_use_numexpr(self, expression: str) -> bool:
        """检查表达式是否可以用numexpr求值"""
        unsupported = {'Integral', 'Derivative', 'Sum', 'Product'}
        return not any(op in expression for op in unsupported)

    def add_symbol(self, name: str):
        """添加符号变量"""
        if name not in self._symbols:
            self._symbols[name] = sp.Symbol(name)

    def get_symbols(self) -> List[str]:
        """获取所有符号变量"""
        return list(self._symbols.keys())
