"""偏微分方程（PDE）求解模块"""

import numpy as np
from typing import Callable, Tuple, Optional, Dict, Any
from abc import ABC, abstractmethod


class PDESolver(ABC):
    """PDE求解器基类"""

    def __init__(self, equation_type: str = 'heat'):
        self.equation_type = equation_type
        self.result: Optional[np.ndarray] = None
        self.x_grid: Optional[np.ndarray] = None
        self.t_grid: Optional[np.ndarray] = None

    @abstractmethod
    def solve(
        self,
        x_range: Tuple[float, float],
        t_range: Tuple[float, float],
        nx: int,
        nt: int,
        initial_condition: Callable,
        boundary_conditions: Dict[str, Callable],
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pass


class FiniteDifference(PDESolver):
    """有限差分法求解器"""

    def solve(
        self,
        x_range: Tuple[float, float],
        t_range: Tuple[float, float],
        nx: int,
        nt: int,
        initial_condition: Callable,
        boundary_conditions: Dict[str, Callable],
        alpha: float = 0.01,
        method: str = 'explicit',
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x0, xf = x_range
        t0, tf = t_range

        dx = (xf - x0) / (nx - 1)
        dt = (tf - t0) / (nt - 1)

        self.x_grid = np.linspace(x0, xf, nx)
        self.t_grid = np.linspace(t0, tf, nt)

        self.result = np.zeros((nt, nx))
        self.result[0, :] = initial_condition(self.x_grid)

        if self.equation_type == 'heat':
            self._solve_heat(dx, dt, alpha, method, boundary_conditions)
        elif self.equation_type == 'wave':
            self._solve_wave(dx, dt, alpha, boundary_conditions)
        elif self.equation_type == 'diffusion':
            self._solve_heat(dx, dt, alpha, method, boundary_conditions)
        else:
            raise ValueError(f"不支持的方程类型: {self.equation_type}")

        return self.x_grid, self.t_grid, self.result

    def _solve_heat(
        self,
        dx: float,
        dt: float,
        alpha: float,
        method: str,
        bc: Dict[str, Callable]
    ):
        r = alpha * dt / dx ** 2
        nt, nx = self.result.shape

        if method == 'explicit':
            for n in range(nt - 1):
                self.result[n + 1, 1:-1] = (
                    self.result[n, 1:-1]
                    + r * (self.result[n, 2:] - 2 * self.result[n, 1:-1] + self.result[n, :-2])
                )
                self._apply_boundary_conditions(n + 1, bc)

        elif method == 'implicit':
            A = self._build_tridiagonal_matrix(nx - 2, r)
            for n in range(nt - 1):
                b = self.result[n, 1:-1].copy()
                b[0] += r * bc.get('left', lambda t: 0)(self.t_grid[n + 1])
                b[-1] += r * bc.get('right', lambda t: 0)(self.t_grid[n + 1])
                self.result[n + 1, 1:-1] = np.linalg.solve(A, b)
                self._apply_boundary_conditions(n + 1, bc)

        elif method == 'crank-nicolson':
            r_half = r / 2
            A = self._build_tridiagonal_matrix(nx - 2, r_half, diag=1 + r)
            B = self._build_tridiagonal_matrix_cn_b(nx - 2, r_half, diag=1 - r)
            for n in range(nt - 1):
                b = B @ self.result[n, 1:-1]
                b[0] += r_half * (
                    bc.get('left', lambda t: 0)(self.t_grid[n])
                    + bc.get('left', lambda t: 0)(self.t_grid[n + 1])
                )
                b[-1] += r_half * (
                    bc.get('right', lambda t: 0)(self.t_grid[n])
                    + bc.get('right', lambda t: 0)(self.t_grid[n + 1])
                )
                self.result[n + 1, 1:-1] = np.linalg.solve(A, b)
                self._apply_boundary_conditions(n + 1, bc)
        else:
            raise ValueError(f"未知的方法: {method}")

    def _solve_wave(
        self,
        dx: float,
        dt: float,
        c: float,
        bc: Dict[str, Callable]
    ):
        r = c * dt / dx
        nt, nx = self.result.shape

        self.result[1, 1:-1] = (
            self.result[0, 1:-1]
            + 0.5 * r ** 2 * (self.result[0, 2:] - 2 * self.result[0, 1:-1] + self.result[0, :-2])
        )
        self._apply_boundary_conditions(1, bc)

        for n in range(1, nt - 1):
            self.result[n + 1, 1:-1] = (
                2 * self.result[n, 1:-1] - self.result[n - 1, 1:-1]
                + r ** 2 * (self.result[n, 2:] - 2 * self.result[n, 1:-1] + self.result[n, :-2])
            )
            self._apply_boundary_conditions(n + 1, bc)

    def _build_tridiagonal_matrix(
        self,
        size: int,
        r: float,
        diag: float = None
    ) -> np.ndarray:
        if diag is None:
            diag = 1 + 2 * r
        A = np.diag(diag * np.ones(size))
        A += np.diag(-r * np.ones(size - 1), k=1)
        A += np.diag(-r * np.ones(size - 1), k=-1)
        return A

    def _build_tridiagonal_matrix_cn_b(
        self,
        size: int,
        r: float,
        diag: float
    ) -> np.ndarray:
        B = np.diag(diag * np.ones(size))
        B += np.diag(r * np.ones(size - 1), k=1)
        B += np.diag(r * np.ones(size - 1), k=-1)
        return B

    def _apply_boundary_conditions(self, n: int, bc: Dict[str, Callable]):
        if 'left' in bc:
            self.result[n, 0] = bc['left'](self.t_grid[n])
        if 'right' in bc:
            self.result[n, -1] = bc['right'](self.t_grid[n])

    def get_solution_at_time(self, t: float) -> np.ndarray:
        """获取指定时间的解"""
        idx = np.argmin(np.abs(self.t_grid - t))
        return self.result[idx, :]

    def get_solution_at_position(self, x: float) -> np.ndarray:
        """获取指定位置的时间序列"""
        idx = np.argmin(np.abs(self.x_grid - x))
        return self.result[:, idx]
