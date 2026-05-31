"""常微分方程（ODE）求解模块"""

import numpy as np
from typing import Callable, List, Tuple, Optional, Dict, Any
from abc import ABC, abstractmethod


class ODESolver(ABC):
    """ODE求解器基类"""

    def __init__(self, func: Callable):
        self.func = func
        self.t: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.n_steps: int = 0

    @abstractmethod
    def solve(
        self,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        dt: float,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        pass

    def get_solution(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.t, self.y


class Euler(ODESolver):
    """欧拉法"""

    def solve(
        self,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        dt: float,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        t0, tf = t_span
        n_steps = int((tf - t0) / dt) + 1
        self.t = np.linspace(t0, tf, n_steps)
        self.y = np.zeros((n_steps, len(y0)))
        self.y[0] = y0
        self.n_steps = n_steps

        for i in range(n_steps - 1):
            self.y[i + 1] = self.y[i] + dt * self.func(self.t[i], self.y[i])

        return self.t, self.y


class RK4(ODESolver):
    """四阶龙格-库塔法"""

    def solve(
        self,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        dt: float,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        t0, tf = t_span
        n_steps = int((tf - t0) / dt) + 1
        self.t = np.linspace(t0, tf, n_steps)
        self.y = np.zeros((n_steps, len(y0)))
        self.y[0] = y0
        self.n_steps = n_steps

        for i in range(n_steps - 1):
            k1 = self.func(self.t[i], self.y[i])
            k2 = self.func(self.t[i] + dt / 2, self.y[i] + dt / 2 * k1)
            k3 = self.func(self.t[i] + dt / 2, self.y[i] + dt / 2 * k2)
            k4 = self.func(self.t[i] + dt, self.y[i] + dt * k3)
            self.y[i + 1] = self.y[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        return self.t, self.y


class RK45(ODESolver):
    """RK45自适应步长法（Fehlberg）"""

    def __init__(self, func: Callable):
        super().__init__(func)
        self._a2 = 1 / 4
        self._a3 = 3 / 8
        self._a4 = 12 / 13
        self._a5 = 1.0
        self._a6 = 1 / 2

        self._c2 = [1 / 4]
        self._c3 = [3 / 32, 9 / 32]
        self._c4 = [1932 / 2197, -7200 / 2197, 7296 / 2197]
        self._c5 = [439 / 216, -8, 3680 / 513, -845 / 4104]
        self._c6 = [-8 / 27, 2, -3544 / 2565, 1859 / 4104, -11 / 40]

        self._b1 = [16 / 135, 0, 6656 / 12825, 28561 / 56430, -9 / 50, 2 / 55]
        self._b2 = [25 / 216, 0, 1408 / 2565, 2197 / 4104, -1 / 5, 0]

    def solve(
        self,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        dt: float,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        max_steps: int = 10000,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        t0, tf = t_span
        t = t0
        y = np.array(y0, dtype=float)
        h = dt

        t_list = [t]
        y_list = [y.copy()]

        steps = 0
        while t < tf and steps < max_steps:
            if t + h > tf:
                h = tf - t

            k1 = self.func(t, y)
            k2 = self.func(t + self._a2 * h, y + h * (self._c2[0] * k1))
            k3 = self.func(t + self._a3 * h, y + h * (self._c3[0] * k1 + self._c3[1] * k2))
            k4 = self.func(t + self._a4 * h, y + h * (self._c4[0] * k1 + self._c4[1] * k2 + self._c4[2] * k3))
            k5 = self.func(t + self._a5 * h, y + h * (self._c5[0] * k1 + self._c5[1] * k2 + self._c5[2] * k3 + self._c5[3] * k4))
            k6 = self.func(t + self._a6 * h, y + h * (self._c6[0] * k1 + self._c6[1] * k2 + self._c6[2] * k3 + self._c6[3] * k4 + self._c6[4] * k5))

            y4 = y + h * (self._b2[0] * k1 + self._b2[2] * k3 + self._b2[3] * k4 + self._b2[4] * k5)
            y5 = y + h * (self._b1[0] * k1 + self._b1[2] * k3 + self._b1[3] * k4 + self._b1[4] * k5 + self._b1[5] * k6)

            error = np.max(np.abs(y5 - y4) / (atol + rtol * np.maximum(np.abs(y), np.abs(y5))))

            if error <= 1.0:
                t = t + h
                y = y5
                t_list.append(t)
                y_list.append(y.copy())

            h = h * min(5.0, max(0.2, 0.9 * error ** (-0.2)))
            steps += 1

        self.t = np.array(t_list)
        self.y = np.array(y_list)
        self.n_steps = len(t_list)

        return self.t, self.y


def create_solver(method: str, func: Callable) -> ODESolver:
    """工厂函数创建求解器"""
    solvers = {
        'euler': Euler,
        'rk4': RK4,
        'rk45': RK45,
    }
    method = method.lower()
    if method not in solvers:
        raise ValueError(f"未知的求解器方法: {method}，可用方法: {list(solvers.keys())}")
    return solvers[method](func)
