"""代码执行沙箱模块"""

from __future__ import annotations

import numpy as np
from typing import Dict, Any, Optional, Callable, Tuple
import RestrictedPython
from RestrictedPython import compile_restricted, safe_globals
from RestrictedPython.Eval import default_guarded_getitem
from RestrictedPython.Guards import full_write_guard, guarded_iter_unpack_sequence
import traceback


class Sandbox:
    """代码执行沙箱，用于安全执行用户脚本"""

    def __init__(self):
        self._allowed_modules = {
            'numpy': np,
            'np': np,
            'math': __import__('math'),
            'random': __import__('random'),
        }

    def _build_safe_globals(self) -> Dict[str, Any]:
        """构建安全的全局命名空间"""
        safe_globals_dict = safe_globals.copy()

        safe_globals_dict['_getitem_'] = default_guarded_getitem
        safe_globals_dict['_write_'] = full_write_guard
        safe_globals_dict['_getiter_'] = iter
        safe_globals_dict['_unpack_sequence_'] = guarded_iter_unpack_sequence

        safe_globals_dict['np'] = np
        safe_globals_dict['numpy'] = np
        safe_globals_dict['math'] = __import__('math')
        safe_globals_dict['random'] = __import__('random')

        safe_globals_dict['sin'] = np.sin
        safe_globals_dict['cos'] = np.cos
        safe_globals_dict['tan'] = np.tan
        safe_globals_dict['exp'] = np.exp
        safe_globals_dict['log'] = np.log
        safe_globals_dict['sqrt'] = np.sqrt
        safe_globals_dict['abs'] = abs
        safe_globals_dict['min'] = min
        safe_globals_dict['max'] = max
        safe_globals_dict['sum'] = sum
        safe_globals_dict['len'] = len
        safe_globals_dict['range'] = range
        safe_globals_dict['list'] = list
        safe_globals_dict['dict'] = dict
        safe_globals_dict['float'] = float
        safe_globals_dict['int'] = int
        safe_globals_dict['str'] = str
        safe_globals_dict['bool'] = bool
        safe_globals_dict['tuple'] = tuple
        safe_globals_dict['set'] = set

        safe_globals_dict['pi'] = np.pi
        safe_globals_dict['e'] = np.e

        return safe_globals_dict

    def execute(self, code: str, local_vars: Optional[Dict[str, Any]] = None) -> Tuple[bool, Dict[str, Any], str]:
        """在沙箱中执行代码"""
        if local_vars is None:
            local_vars = {}

        try:
            byte_code = compile_restricted(code, '<user_script>', 'exec')
            safe_globals_dict = self._build_safe_globals()
            exec(byte_code, safe_globals_dict, local_vars)
            return True, local_vars, ""
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
            return False, local_vars, error_msg

    def evaluate(self, expression: str, local_vars: Optional[Dict[str, Any]] = None) -> Tuple[bool, Any, str]:
        """在沙箱中求值表达式"""
        if local_vars is None:
            local_vars = {}

        try:
            byte_code = compile_restricted(expression, '<user_expression>', 'eval')
            safe_globals_dict = self._build_safe_globals()
            result = eval(byte_code, safe_globals_dict, local_vars)
            return True, result, ""
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            return False, None, error_msg

    def compile_model_function(self, code: str, function_name: str = 'model_func') -> Tuple[bool, Optional[Callable], str]:
        """编译模型函数"""
        try:
            byte_code = compile_restricted(code, '<model_script>', 'exec')
            safe_globals_dict = self._build_safe_globals()
            local_vars = {}
            exec(byte_code, safe_globals_dict, local_vars)

            if function_name in local_vars:
                return True, local_vars[function_name], ""
            else:
                return False, None, f"未找到函数 '{function_name}'"
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
            return False, None, error_msg


class SimpleSandbox:
    """简化版沙箱，不依赖RestrictedPython"""

    def __init__(self):
        self._blocked_keywords = [
            '__import__', 'open', 'exec', 'eval', 'compile',
            'os', 'sys', 'subprocess', 'shutil', 'socket',
            'requests', 'urllib', 'ftplib',
            'remove', 'delete', 'unlink', 'rmdir',
            'chmod', 'chown',
        ]

    def _check_code(self, code: str) -> Tuple[bool, str]:
        """检查代码是否包含危险关键词"""
        for keyword in self._blocked_keywords:
            if keyword in code:
                return False, f"代码包含禁止的关键词: {keyword}"
        return True, ""

    def execute(self, code: str, local_vars: Optional[Dict[str, Any]] = None) -> Tuple[bool, Dict[str, Any], str]:
        """执行代码"""
        if local_vars is None:
            local_vars = {}

        safe, msg = self._check_code(code)
        if not safe:
            return False, local_vars, msg

        try:
            safe_globals = {
                '__builtins__': {
                    'abs': abs, 'min': min, 'max': max, 'sum': sum,
                    'len': len, 'range': range, 'list': list, 'dict': dict,
                    'float': float, 'int': int, 'str': str, 'bool': bool,
                    'tuple': tuple, 'set': set, 'map': map, 'filter': filter,
                    'round': round, 'pow': pow, 'divmod': divmod,
                },
                'np': np,
                'numpy': np,
                'math': __import__('math'),
                'sin': np.sin, 'cos': np.cos, 'tan': np.tan,
                'asin': np.arcsin, 'acos': np.arccos, 'atan': np.arctan,
                'exp': np.exp, 'log': np.log, 'log10': np.log10,
                'sqrt': np.sqrt, 'pi': np.pi, 'e': np.e,
            }

            exec(code, safe_globals, local_vars)
            return True, local_vars, ""
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
            return False, local_vars, error_msg

    def evaluate(self, expression: str, local_vars: Optional[Dict[str, Any]] = None) -> Tuple[bool, Any, str]:
        """求值表达式"""
        if local_vars is None:
            local_vars = {}

        safe, msg = self._check_code(expression)
        if not safe:
            return False, None, msg

        try:
            safe_globals = {
                '__builtins__': {
                    'abs': abs, 'min': min, 'max': max, 'sum': sum,
                    'round': round, 'pow': pow,
                },
                'np': np,
                'sin': np.sin, 'cos': np.cos, 'tan': np.tan,
                'asin': np.arcsin, 'acos': np.arccos, 'atan': np.arctan,
                'exp': np.exp, 'log': np.log, 'log10': np.log10,
                'sqrt': np.sqrt, 'pi': np.pi, 'e': np.e,
            }

            result = eval(expression, safe_globals, local_vars)
            return True, result, ""
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            return False, None, error_msg


def create_sandbox(use_restricted: bool = True) -> Sandbox | SimpleSandbox:
    """创建沙箱实例"""
    if use_restricted:
        try:
            return Sandbox()
        except Exception:
            return SimpleSandbox()
    else:
        return SimpleSandbox()
