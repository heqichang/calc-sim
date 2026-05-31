"""线性代数运算模块"""

import numpy as np
import scipy.linalg as la
from typing import Dict, Any, Tuple, Optional, Union, List


class LinearAlgebra:
    """线性代数运算类"""

    @staticmethod
    def matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """矩阵乘法"""
        return A @ B

    @staticmethod
    def matrix_add(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """矩阵加法"""
        return A + B

    @staticmethod
    def matrix_subtract(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """矩阵减法"""
        return A - B

    @staticmethod
    def scalar_multiply(A: np.ndarray, scalar: float) -> np.ndarray:
        """标量乘法"""
        return scalar * A

    @staticmethod
    def transpose(A: np.ndarray) -> np.ndarray:
        """转置"""
        return A.T

    @staticmethod
    def inverse(A: np.ndarray) -> np.ndarray:
        """逆矩阵"""
        return la.inv(A)

    @staticmethod
    def determinant(A: np.ndarray) -> float:
        """行列式"""
        return la.det(A)

    @staticmethod
    def trace(A: np.ndarray) -> float:
        """迹"""
        return np.trace(A)

    @staticmethod
    def norm(A: np.ndarray, ord: Optional[str] = None) -> float:
        """范数"""
        return la.norm(A, ord=ord)

    @staticmethod
    def rank(A: np.ndarray) -> int:
        """秩"""
        return la.matrix_rank(A)

    @staticmethod
    def lu_decomposition(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """LU分解"""
        P, L, U = la.lu(A)
        return P, L, U

    @staticmethod
    def qr_decomposition(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """QR分解"""
        Q, R = la.qr(A)
        return Q, R

    @staticmethod
    def cholesky_decomposition(A: np.ndarray) -> np.ndarray:
        """Cholesky分解"""
        return la.cholesky(A)

    @staticmethod
    def svd(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """奇异值分解"""
        U, S, Vh = la.svd(A)
        return U, S, Vh

    @staticmethod
    def eigenvalues(A: np.ndarray) -> np.ndarray:
        """特征值"""
        return la.eigvals(A)

    @staticmethod
    def eigenvectors(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """特征值和特征向量"""
        eigenvalues, eigenvectors = la.eig(A)
        return eigenvalues, eigenvectors

    @staticmethod
    def solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """求解线性方程组 Ax = b"""
        return la.solve(A, b)

    @staticmethod
    def solve_least_squares(A: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """最小二乘求解"""
        x, residuals, rank, s = la.lstsq(A, b)
        return x, residuals, rank, s

    @staticmethod
    def matrix_power(A: np.ndarray, n: int) -> np.ndarray:
        """矩阵幂"""
        return la.matrix_power(A, n)

    @staticmethod
    def matrix_exponential(A: np.ndarray) -> np.ndarray:
        """矩阵指数"""
        return la.expm(A)

    @staticmethod
    def matrix_sqrt(A: np.ndarray) -> np.ndarray:
        """矩阵平方根"""
        return la.sqrtm(A)

    @staticmethod
    def condition_number(A: np.ndarray) -> float:
        """条件数"""
        return np.linalg.cond(A)

    @staticmethod
    def create_identity(n: int) -> np.ndarray:
        """创建单位矩阵"""
        return np.eye(n)

    @staticmethod
    def create_zeros(shape: Tuple[int, ...]) -> np.ndarray:
        """创建零矩阵"""
        return np.zeros(shape)

    @staticmethod
    def create_ones(shape: Tuple[int, ...]) -> np.ndarray:
        """创建全1矩阵"""
        return np.ones(shape)

    @staticmethod
    def create_diagonal(diagonal: np.ndarray) -> np.ndarray:
        """创建对角矩阵"""
        return np.diag(diagonal)

    @staticmethod
    def is_symmetric(A: np.ndarray, tol: float = 1e-10) -> bool:
        """判断是否对称"""
        return np.allclose(A, A.T, atol=tol)

    @staticmethod
    def is_positive_definite(A: np.ndarray) -> bool:
        """判断是否正定"""
        try:
            la.cholesky(A)
            return True
        except la.LinAlgError:
            return False

    @staticmethod
    def is_orthogonal(A: np.ndarray, tol: float = 1e-10) -> bool:
        """判断是否正交"""
        return np.allclose(A @ A.T, np.eye(A.shape[0]), atol=tol)

    @staticmethod
    def outer_product(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """外积"""
        return np.outer(u, v)

    @staticmethod
    def inner_product(u: np.ndarray, v: np.ndarray) -> float:
        """内积"""
        return np.dot(u, v)

    @staticmethod
    def cross_product(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """叉积"""
        return np.cross(u, v)
