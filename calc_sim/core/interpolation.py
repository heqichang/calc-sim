"""插值与拟合模块"""

import numpy as np
import scipy.interpolate as spi
from typing import Callable, Tuple, Optional, Union, List
from abc import ABC, abstractmethod


class Interpolator(ABC):
    """插值器基类"""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.array(x, dtype=float)
        self.y = np.array(y, dtype=float)
        self.interp_func: Optional[Callable] = None

    @abstractmethod
    def fit(self) -> None:
        pass

    def __call__(self, x_new: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if self.interp_func is None:
            self.fit()
        return self.interp_func(x_new)

    def evaluate(self, x_new: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return self.__call__(x_new)


class LinearInterpolator(Interpolator):
    """线性插值"""

    def fit(self) -> None:
        self.interp_func = spi.interp1d(self.x, self.y, kind='linear', fill_value='extrapolate')


class SplineInterpolator(Interpolator):
    """样条插值"""

    def __init__(self, x: np.ndarray, y: np.ndarray, kind: str = 'cubic'):
        super().__init__(x, y)
        self.kind = kind

    def fit(self) -> None:
        self.interp_func = spi.interp1d(self.x, self.y, kind=self.kind, fill_value='extrapolate')


class NearestInterpolator(Interpolator):
    """最近邻插值"""

    def fit(self) -> None:
        self.interp_func = spi.interp1d(self.x, self.y, kind='nearest', fill_value='extrapolate')


class AkimaInterpolator(Interpolator):
    """Akima插值"""

    def fit(self) -> None:
        self.interp_func = spi.Akima1DInterpolator(self.x, self.y)


class PchipInterpolator(Interpolator):
    """保形三次插值"""

    def fit(self) -> None:
        self.interp_func = spi.PchipInterpolator(self.x, self.y)


class BSplineInterpolator(Interpolator):
    """B样条插值"""

    def __init__(self, x: np.ndarray, y: np.ndarray, k: int = 3):
        super().__init__(x, y)
        self.k = k

    def fit(self) -> None:
        t, c, k = spi.splrep(self.x, self.y, k=self.k)
        self.interp_func = lambda x: spi.splev(x, (t, c, k))


class LeastSquaresFit:
    """最小二乘拟合"""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.array(x, dtype=float)
        self.y = np.array(y, dtype=float)
        self.coefficients: Optional[np.ndarray] = None
        self.func: Optional[Callable] = None

    def fit_polynomial(self, degree: int) -> np.ndarray:
        """多项式拟合"""
        self.coefficients = np.polyfit(self.x, self.y, degree)
        self.func = np.poly1d(self.coefficients)
        return self.coefficients

    def fit_custom(self, model_func: Callable, p0: Optional[np.ndarray] = None) -> np.ndarray:
        """自定义模型拟合"""
        from scipy.optimize import curve_fit
        self.coefficients, _ = curve_fit(model_func, self.x, self.y, p0=p0)
        self.func = lambda x: model_func(x, *self.coefficients)
        return self.coefficients

    def evaluate(self, x_new: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if self.func is None:
            raise ValueError("请先调用 fit_* 方法进行拟合")
        return self.func(x_new)

    def get_r_squared(self) -> float:
        """计算R²"""
        if self.func is None:
            raise ValueError("请先调用 fit_* 方法进行拟合")
        y_pred = self.func(self.x)
        ss_res = np.sum((self.y - y_pred) ** 2)
        ss_tot = np.sum((self.y - np.mean(self.y)) ** 2)
        return 1 - (ss_res / ss_tot)


class Spline2D:
    """2D样条插值"""

    def __init__(self, x: np.ndarray, y: np.ndarray, z: np.ndarray):
        self.x = np.array(x, dtype=float)
        self.y = np.array(y, dtype=float)
        self.z = np.array(z, dtype=float)
        self.interp_func: Optional[Callable] = None

    def fit(self, kind: str = 'cubic') -> None:
        self.interp_func = spi.RectBivariateSpline(
            self.x, self.y, self.z, kx=3 if kind == 'cubic' else 1, ky=3 if kind == 'cubic' else 1
        )

    def evaluate(self, x_new: np.ndarray, y_new: np.ndarray) -> np.ndarray:
        if self.interp_func is None:
            self.fit()
        return self.interp_func(x_new, y_new)


def interpolate(
    x: np.ndarray,
    y: np.ndarray,
    method: str = 'linear',
    **kwargs
) -> Interpolator:
    """便捷插值函数"""
    methods = {
        'linear': LinearInterpolator,
        'spline': SplineInterpolator,
        'nearest': NearestInterpolator,
        'akima': AkimaInterpolator,
        'pchip': PchipInterpolator,
        'bspline': BSplineInterpolator,
    }
    method = method.lower()
    if method not in methods:
        raise ValueError(f"未知的插值方法: {method}，可用方法: {list(methods.keys())}")
    return methods[method](x, y, **kwargs)


def fit_polynomial(x: np.ndarray, y: np.ndarray, degree: int) -> Tuple[np.ndarray, Callable]:
    """便捷多项式拟合函数"""
    fitter = LeastSquaresFit(x, y)
    coeffs = fitter.fit_polynomial(degree)
    return coeffs, fitter.func
