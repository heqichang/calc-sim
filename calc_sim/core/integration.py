"""数值积分模块"""

import numpy as np
import scipy.integrate as spi
from typing import Callable, Tuple, Optional, Union
from abc import ABC, abstractmethod


class Integrator(ABC):
    """积分器基类"""

    def __init__(self, func: Callable):
        self.func = func

    @abstractmethod
    def integrate(self, a: float, b: float, **kwargs) -> float:
        pass


class Trapezoidal(Integrator):
    """梯形法"""

    def integrate(self, a: float, b: float, n: int = 1000, **kwargs) -> float:
        x = np.linspace(a, b, n)
        y = self.func(x)
        return spi.trapz(y, x)


class Simpson(Integrator):
    """Simpson法"""

    def integrate(self, a: float, b: float, n: int = 1000, **kwargs) -> float:
        if n % 2 == 0:
            n += 1
        x = np.linspace(a, b, n)
        y = self.func(x)
        return spi.simpson(y, x)


class GaussQuadrature(Integrator):
    """高斯求积"""

    def integrate(self, a: float, b: float, n: int = 5, **kwargs) -> float:
        x, w = np.polynomial.legendre.leggauss(n)
        x_mapped = 0.5 * (b - a) * x + 0.5 * (b + a)
        w_mapped = 0.5 * (b - a) * w
        return np.sum(w_mapped * self.func(x_mapped))


class AdaptiveQuadrature(Integrator):
    """自适应求积"""

    def integrate(self, a: float, b: float, tol: float = 1e-8, **kwargs) -> float:
        result, _ = spi.quad(self.func, a, b, epsabs=tol)
        return result


class Romberg(Integrator):
    """Romberg积分"""

    def integrate(self, a: float, b: float, n: int = 10, **kwargs) -> float:
        x = np.linspace(a, b, 2 ** n + 1)
        y = self.func(x)
        return spi.romb(y, dx=(b - a) / (2 ** n))


class MonteCarlo(Integrator):
    """蒙特卡洛积分"""

    def integrate(self, a: float, b: float, n_samples: int = 100000, **kwargs) -> float:
        samples = np.random.uniform(a, b, n_samples)
        values = self.func(samples)
        return (b - a) * np.mean(values)


def integrate(
    func: Callable,
    a: float,
    b: float,
    method: str = 'quad',
    **kwargs
) -> float:
    """便捷积分函数"""
    methods = {
        'trapz': Trapezoidal,
        'simpson': Simpson,
        'gauss': GaussQuadrature,
        'quad': AdaptiveQuadrature,
        'romberg': Romberg,
        'monte_carlo': MonteCarlo,
    }
    method = method.lower()
    if method not in methods:
        raise ValueError(f"未知的积分方法: {method}，可用方法: {list(methods.keys())}")
    integrator = methods[method](func)
    return integrator.integrate(a, b, **kwargs)


def integrate_array(y: np.ndarray, x: Optional[np.ndarray] = None, method: str = 'trapz') -> float:
    """对数组数据积分"""
    if x is None:
        x = np.arange(len(y))
    method = method.lower()
    if method == 'trapz':
        return spi.trapz(y, x)
    elif method == 'simpson':
        return spi.simpson(y, x)
    elif method == 'romb':
        return spi.romb(y, dx=x[1] - x[0])
    else:
        raise ValueError(f"不支持的数组积分方法: {method}")
