"""随机数生成与统计分布模块"""

import numpy as np
from typing import Tuple, Optional, Union, Dict, Any
from dataclasses import dataclass


class RandomGenerator:
    """随机数生成器"""

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self.seed = seed

    def set_seed(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.seed = seed

    def uniform(self, low: float = 0.0, high: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """均匀分布"""
        return self.rng.uniform(low, high, size)

    def normal(self, loc: float = 0.0, scale: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """正态分布"""
        return self.rng.normal(loc, scale, size)

    def gaussian(self, loc: float = 0.0, scale: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """高斯分布（同正态分布）"""
        return self.normal(loc, scale, size)

    def poisson(self, lam: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """泊松分布"""
        return self.rng.poisson(lam, size)

    def exponential(self, scale: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """指数分布"""
        return self.rng.exponential(scale, size)

    def gamma(self, shape: float = 1.0, scale: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """伽马分布"""
        return self.rng.gamma(shape, scale, size)

    def beta(self, a: float = 1.0, b: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """Beta分布"""
        return self.rng.beta(a, b, size)

    def binomial(self, n: int = 1, p: float = 0.5, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """二项分布"""
        return self.rng.binomial(n, p, size)

    def multinomial(self, n: int, pvals: np.ndarray, size: Optional[int] = None) -> np.ndarray:
        """多项分布"""
        return self.rng.multinomial(n, pvals, size)

    def geometric(self, p: float = 0.5, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """几何分布"""
        return self.rng.geometric(p, size)

    def hypergeometric(self, ngood: int, nbad: int, nsample: int, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """超几何分布"""
        return self.rng.hypergeometric(ngood, nbad, nsample, size)

    def laplace(self, loc: float = 0.0, scale: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """拉普拉斯分布"""
        return self.rng.laplace(loc, scale, size)

    def logistic(self, loc: float = 0.0, scale: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """Logistic分布"""
        return self.rng.logistic(loc, scale, size)

    def lognormal(self, mean: float = 0.0, sigma: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """对数正态分布"""
        return self.rng.lognormal(mean, sigma, size)

    def rayleigh(self, scale: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """瑞利分布"""
        return self.rng.rayleigh(scale, size)

    def cauchy(self, loc: float = 0.0, scale: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """柯西分布"""
        return self.rng.standard_cauchy(size) * scale + loc

    def triangular(self, left: float = 0.0, mode: float = 0.5, right: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """三角分布"""
        return self.rng.triangular(left, mode, right, size)

    def weibull(self, a: float = 1.0, size: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        """Weibull分布"""
        return self.rng.weibull(a, size)

    def dirichlet(self, alpha: np.ndarray, size: Optional[int] = None) -> np.ndarray:
        """Dirichlet分布"""
        return self.rng.dirichlet(alpha, size)

    def choice(self, a: Union[np.ndarray, int], size: Optional[Tuple[int, ...]] = None, replace: bool = True, p: Optional[np.ndarray] = None) -> np.ndarray:
        """随机选择"""
        return self.rng.choice(a, size, replace, p)

    def shuffle(self, a: np.ndarray) -> np.ndarray:
        """随机打乱"""
        arr = a.copy()
        self.rng.shuffle(arr)
        return arr

    def permutation(self, a: Union[np.ndarray, int]) -> np.ndarray:
        """随机排列"""
        return self.rng.permutation(a)


@dataclass
class StatisticsResult:
    mean: float
    variance: float
    std: float
    min: float
    max: float
    median: float
    q25: float
    q75: float
    skewness: float
    kurtosis: float


class Statistics:
    """统计分析类"""

    @staticmethod
    def mean(data: np.ndarray) -> float:
        return np.mean(data)

    @staticmethod
    def median(data: np.ndarray) -> float:
        return np.median(data)

    @staticmethod
    def variance(data: np.ndarray, ddof: int = 0) -> float:
        return np.var(data, ddof=ddof)

    @staticmethod
    def std(data: np.ndarray, ddof: int = 0) -> float:
        return np.std(data, ddof=ddof)

    @staticmethod
    def min(data: np.ndarray) -> float:
        return np.min(data)

    @staticmethod
    def max(data: np.ndarray) -> float:
        return np.max(data)

    @staticmethod
    def range(data: np.ndarray) -> float:
        return np.max(data) - np.min(data)

    @staticmethod
    def percentile(data: np.ndarray, q: float) -> float:
        return np.percentile(data, q)

    @staticmethod
    def quantile(data: np.ndarray, q: float) -> float:
        return np.quantile(data, q)

    @staticmethod
    def skewness(data: np.ndarray) -> float:
        from scipy.stats import skew
        return skew(data)

    @staticmethod
    def kurtosis(data: np.ndarray) -> float:
        from scipy.stats import kurtosis
        return kurtosis(data)

    @staticmethod
    def covariance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.cov(x, y)

    @staticmethod
    def correlation(x: np.ndarray, y: np.ndarray) -> float:
        return np.corrcoef(x, y)[0, 1]

    @staticmethod
    def summarize(data: np.ndarray) -> StatisticsResult:
        return StatisticsResult(
            mean=Statistics.mean(data),
            variance=Statistics.variance(data),
            std=Statistics.std(data),
            min=Statistics.min(data),
            max=Statistics.max(data),
            median=Statistics.median(data),
            q25=Statistics.percentile(data, 25),
            q75=Statistics.percentile(data, 75),
            skewness=Statistics.skewness(data),
            kurtosis=Statistics.kurtosis(data)
        )

    @staticmethod
    def histogram(data: np.ndarray, bins: int = 10, range: Optional[Tuple[float, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
        return np.histogram(data, bins=bins, range=range)

    @staticmethod
    def confidence_interval(data: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
        from scipy.stats import t
        n = len(data)
        mean = np.mean(data)
        std_err = np.std(data, ddof=1) / np.sqrt(n)
        margin = std_err * t.ppf((1 + confidence) / 2, n - 1)
        return mean - margin, mean + margin


def create_random_generator(seed: Optional[int] = None) -> RandomGenerator:
    """创建随机数生成器"""
    return RandomGenerator(seed)
