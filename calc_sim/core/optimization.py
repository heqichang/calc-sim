"""数值优化模块"""

import numpy as np
import scipy.optimize as opt
from typing import Callable, Tuple, Optional, Dict, Any, List
from abc import ABC, abstractmethod


class Optimizer(ABC):
    """优化器基类"""

    def __init__(self, func: Callable, grad: Optional[Callable] = None):
        self.func = func
        self.grad = grad
        self.history: List[Dict[str, Any]] = []

    @abstractmethod
    def optimize(
        self,
        x0: np.ndarray,
        **kwargs
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        pass

    def _log_iteration(self, x: np.ndarray, f: float, grad: Optional[np.ndarray] = None):
        self.history.append({
            'x': x.copy(),
            'f': f,
            'grad': grad.copy() if grad is not None else None
        })


class GradientDescent(Optimizer):
    """梯度下降法"""

    def optimize(
        self,
        x0: np.ndarray,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-6,
        **kwargs
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        x = np.array(x0, dtype=float)
        self.history = []

        for i in range(max_iter):
            if self.grad is not None:
                g = self.grad(x)
            else:
                g = self._numerical_gradient(x)

            f = self.func(x)
            self._log_iteration(x, f, g)

            x_new = x - learning_rate * g

            if np.linalg.norm(x_new - x) < tol:
                break

            x = x_new

        f_final = self.func(x)
        self._log_iteration(x, f_final)

        return x, f_final, {
            'n_iter': len(self.history) - 1,
            'converged': len(self.history) < max_iter,
            'history': self.history
        }

    def _numerical_gradient(self, x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        g = np.zeros_like(x)
        for i in range(len(x)):
            x_plus = x.copy()
            x_plus[i] += eps
            x_minus = x.copy()
            x_minus[i] -= eps
            g[i] = (self.func(x_plus) - self.func(x_minus)) / (2 * eps)
        return g


class LBFGS(Optimizer):
    """L-BFGS方法"""

    def optimize(
        self,
        x0: np.ndarray,
        max_iter: int = 1000,
        tol: float = 1e-8,
        **kwargs
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        self.history = []

        def callback(x):
            self._log_iteration(x, self.func(x))

        result = opt.minimize(
            self.func,
            x0,
            jac=self.grad,
            method='L-BFGS-B',
            callback=callback,
            options={'maxiter': max_iter, 'ftol': tol}
        )

        return result.x, result.fun, {
            'n_iter': result.nit,
            'converged': result.success,
            'message': result.message,
            'history': self.history
        }


class NelderMead(Optimizer):
    """Nelder-Mead单纯形法（无导数）"""

    def optimize(
        self,
        x0: np.ndarray,
        max_iter: int = 1000,
        tol: float = 1e-8,
        **kwargs
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        self.history = []

        def callback(x):
            self._log_iteration(x, self.func(x))

        result = opt.minimize(
            self.func,
            x0,
            method='Nelder-Mead',
            callback=callback,
            options={'maxiter': max_iter, 'xatol': tol}
        )

        return result.x, result.fun, {
            'n_iter': result.nit,
            'converged': result.success,
            'message': result.message,
            'history': self.history
        }


class ConjugateGradient(Optimizer):
    """共轭梯度法"""

    def optimize(
        self,
        x0: np.ndarray,
        max_iter: int = 1000,
        tol: float = 1e-8,
        **kwargs
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        self.history = []

        def callback(x):
            self._log_iteration(x, self.func(x))

        result = opt.minimize(
            self.func,
            x0,
            jac=self.grad,
            method='CG',
            callback=callback,
            options={'maxiter': max_iter, 'gtol': tol}
        )

        return result.x, result.fun, {
            'n_iter': result.nit,
            'converged': result.success,
            'message': result.message,
            'history': self.history
        }


class NewtonCG(Optimizer):
    """Newton-CG方法"""

    def optimize(
        self,
        x0: np.ndarray,
        hess: Optional[Callable] = None,
        max_iter: int = 1000,
        tol: float = 1e-8,
        **kwargs
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        self.history = []

        def callback(x):
            self._log_iteration(x, self.func(x))

        result = opt.minimize(
            self.func,
            x0,
            jac=self.grad,
            hess=hess,
            method='Newton-CG',
            callback=callback,
            options={'maxiter': max_iter, 'xtol': tol}
        )

        return result.x, result.fun, {
            'n_iter': result.nit,
            'converged': result.success,
            'message': result.message,
            'history': self.history
        }


def minimize(
    func: Callable,
    x0: np.ndarray,
    method: str = 'lbfgs',
    grad: Optional[Callable] = None,
    **kwargs
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """便捷优化函数"""
    methods = {
        'gradient_descent': GradientDescent,
        'gd': GradientDescent,
        'lbfgs': LBFGS,
        'l-bfgs': LBFGS,
        'nelder_mead': NelderMead,
        'nm': NelderMead,
        'cg': ConjugateGradient,
        'conjugate_gradient': ConjugateGradient,
        'newton_cg': NewtonCG,
    }
    method = method.lower()
    if method not in methods:
        raise ValueError(f"未知的优化方法: {method}，可用方法: {list(methods.keys())}")
    optimizer = methods[method](func, grad)
    return optimizer.optimize(x0, **kwargs)


def root_scalar(
    func: Callable,
    a: float,
    b: float,
    method: str = 'brentq',
    **kwargs
) -> float:
    """标量方程求根"""
    result = opt.root_scalar(func, bracket=[a, b], method=method, **kwargs)
    return result.root


def root(
    func: Callable,
    x0: np.ndarray,
    jac: Optional[Callable] = None,
    method: str = 'hybr',
    **kwargs
) -> np.ndarray:
    """多维方程求根"""
    result = opt.root(func, x0, jac=jac, method=method, **kwargs)
    return result.x
