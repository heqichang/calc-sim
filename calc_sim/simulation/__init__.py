"""仿真执行模块"""

from __future__ import annotations

import numpy as np
import time
import threading
from typing import Dict, Any, List, Optional, Callable, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import logging

from ..models import Model
from ..core.ode_solver import ODESolver, create_solver
from ..core.pde_solver import PDESolver, FiniteDifference
from ..sandbox import create_sandbox


class SimulationStatus(str, Enum):
    """仿真状态"""
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass
class SimulationConfig:
    """仿真配置"""
    t_start: float = 0.0
    t_end: float = 10.0
    dt: float = 0.01
    solver_method: str = "rk45"
    solver_params: Dict[str, Any] = field(default_factory=dict)
    parameter_overrides: Dict[str, Any] = field(default_factory=dict)
    store_intermediate: bool = True


@dataclass
class SimulationResult:
    """仿真结果"""
    t: np.ndarray = field(default_factory=lambda: np.array([]))
    y: np.ndarray = field(default_factory=lambda: np.array([]))
    variable_names: List[str] = field(default_factory=list)
    status: SimulationStatus = SimulationStatus.IDLE
    error_message: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    n_steps: int = 0
    logs: List[str] = field(default_factory=list)

    def get_variable(self, name: str) -> np.ndarray:
        """获取指定变量的时间序列"""
        if name not in self.variable_names:
            raise KeyError(f"变量 {name} 不存在")
        idx = self.variable_names.index(name)
        return self.y[:, idx]

    def to_dict(self) -> Dict[str, Any]:
        return {
            't': self.t.tolist(),
            'y': self.y.tolist(),
            'variable_names': self.variable_names,
            'status': self.status.value,
            'error_message': self.error_message,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'n_steps': self.n_steps,
            'logs': self.logs
        }


@dataclass
class SimulationProgress:
    """仿真进度"""
    current_time: float = 0.0
    total_time: float = 0.0
    percentage: float = 0.0
    current_step: int = 0
    total_steps: int = 0


class Simulation:
    """仿真类"""

    def __init__(self, model: Model):
        self.model = model
        self.config = SimulationConfig()
        self.result = SimulationResult()
        self.progress = SimulationProgress()
        self.status = SimulationStatus.IDLE
        self._cancel_flag = threading.Event()
        self._pause_flag = threading.Event()
        self._solver: Optional[ODESolver] = None
        self._model_func: Optional[Callable] = None
        self._sandbox = create_sandbox()
        self._logger = logging.getLogger(__name__)

    def set_config(self, config: SimulationConfig):
        """设置仿真配置"""
        self.config = config

    def _compile_model(self) -> bool:
        """编译模型函数"""
        if not self.model.script_code:
            self._log("警告: 模型没有脚本代码，尝试从方程定义构建")
            return self._build_model_from_equations()

        success, func, error = self._sandbox.compile_model_function(
            self.model.script_code, 'model_func'
        )
        if success:
            self._model_func = func
            self._log("模型编译成功")
            return True
        else:
            self._log(f"模型编译失败: {error}")
            return False

    def _build_model_from_equations(self) -> bool:
        """从方程定义构建模型函数"""
        if not self.model.equations:
            self._log("错误: 没有定义方程")
            return False

        code_lines = [
            "import numpy as np",
            "def model_func(t, y, params):",
        ]

        for i, var in enumerate(self.model.state_variables):
            code_lines.append(f"    {var} = y[{i}]")

        for name, param in self.model.parameters.items():
            code_lines.append(f"    {name} = params.get('{name}', {param.default_value})")

        for name, eq in self.model.equations.items():
            code_lines.append(f"    d{name} = {eq.expression}")

        derivatives = ", ".join([f"d{name}" for name in self.model.state_variables])
        code_lines.append(f"    return np.array([{derivatives}])")

        full_code = "\n".join(code_lines)
        self._log(f"自动生成的模型代码:\n{full_code}")

        success, func, error = self._sandbox.compile_model_function(full_code, 'model_func')
        if success:
            self._model_func = func
            self._log("从方程构建模型成功")
            return True
        else:
            self._log(f"构建模型失败: {error}")
            return False

    def _log(self, message: str):
        """记录日志"""
        timestamp = time.strftime("%H:%M:%S")
        log_msg = f"[{timestamp}] {message}"
        self.result.logs.append(log_msg)
        self._logger.info(message)

    def _build_params(self) -> Dict[str, Any]:
        """构建参数字典"""
        params = {}
        for name, param in self.model.parameters.items():
            params[name] = param.default_value
        params.update(self.config.parameter_overrides)
        return params

    def run(self, progress_callback: Optional[Callable[[SimulationProgress], None]] = None) -> SimulationResult:
        """运行仿真"""
        self.status = SimulationStatus.RUNNING
        self.result = SimulationResult()
        self.result.status = SimulationStatus.RUNNING
        self.result.start_time = time.time()
        self._cancel_flag.clear()
        self._pause_flag.clear()

        self._log(f"开始仿真: t ∈ [{self.config.t_start}, {self.config.t_end}], dt={self.config.dt}")
        self._log(f"求解器: {self.config.solver_method}")

        try:
            if not self._compile_model():
                raise RuntimeError("模型编译失败")

            params = self._build_params()
            self._log(f"参数: {params}")

            y0 = self.model.get_initial_values(self.config.parameter_overrides)
            self._log(f"初始条件: {y0}")

            self.result.variable_names = self.model.state_variables.copy()
            if self.model.output_variables:
                self.result.variable_names.extend(self.model.output_variables)

            def f(t, y):
                return self._model_func(t, y, params)

            self._solver = create_solver(self.config.solver_method, f)

            self.progress.total_time = self.config.t_end - self.config.t_start
            self.progress.total_steps = int(self.progress.total_time / self.config.dt) + 1

            if self.config.solver_method in ['euler', 'rk4']:
                self._run_fixed_step(progress_callback)
            else:
                self._run_adaptive(progress_callback)

            if self._cancel_flag.is_set():
                self.status = SimulationStatus.CANCELLED
                self.result.status = SimulationStatus.CANCELLED
                self._log("仿真已取消")
            else:
                self.status = SimulationStatus.COMPLETED
                self.result.status = SimulationStatus.COMPLETED
                self._log("仿真完成")

        except Exception as e:
            self.status = SimulationStatus.ERROR
            self.result.status = SimulationStatus.ERROR
            self.result.error_message = str(e)
            self._log(f"仿真错误: {str(e)}")
            import traceback
            self._log(traceback.format_exc())

        self.result.end_time = time.time()
        return self.result

    def _run_fixed_step(self, progress_callback: Optional[Callable] = None):
        """运行固定步长求解器"""
        t_span = (self.config.t_start, self.config.t_end)
        y0 = self.model.get_initial_values(self.config.parameter_overrides)

        t, y = self._solver.solve(
            t_span, y0, self.config.dt, **self.config.solver_params
        )

        self.result.t = t
        self.result.y = y
        self.result.n_steps = len(t)

        for i in range(len(t)):
            if self._cancel_flag.is_set():
                break
            self.progress.current_time = t[i]
            self.progress.current_step = i
            self.progress.percentage = (t[i] - t_span[0]) / (t_span[1] - t_span[0]) * 100
            if progress_callback:
                progress_callback(self.progress)

    def _run_adaptive(self, progress_callback: Optional[Callable] = None):
        """运行自适应步长求解器"""
        t_span = (self.config.t_start, self.config.t_end)
        y0 = self.model.get_initial_values(self.config.parameter_overrides)

        t, y = self._solver.solve(
            t_span, y0, self.config.dt, **self.config.solver_params
        )

        self.result.t = t
        self.result.y = y
        self.result.n_steps = len(t)

        for i in range(len(t)):
            if self._cancel_flag.is_set():
                break
            self.progress.current_time = t[i]
            self.progress.current_step = i
            self.progress.percentage = (t[i] - t_span[0]) / (t_span[1] - t_span[0]) * 100
            if progress_callback:
                progress_callback(self.progress)

    def cancel(self):
        """取消仿真"""
        self._cancel_flag.set()
        self._log("接收到取消信号")

    def pause(self):
        """暂停仿真"""
        self._pause_flag.set()
        self.status = SimulationStatus.PAUSED
        self._log("仿真已暂停")

    def resume(self):
        """恢复仿真"""
        self._pause_flag.clear()
        self.status = SimulationStatus.RUNNING
        self._log("仿真已恢复")

    def get_logs(self) -> List[str]:
        """获取日志"""
        return self.result.logs


class ParameterSweep:
    """参数扫描类"""

    def __init__(self, model: Model):
        self.model = model
        self.results: List[Dict[str, Any]] = []

    def run_sweep(
        self,
        param_name: str,
        param_values: List[Any],
        sim_config: SimulationConfig,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> List[Dict[str, Any]]:
        """运行参数扫描"""
        self.results = []
        n_total = len(param_values)

        for i, value in enumerate(param_values):
            sim = Simulation(self.model)
            config = sim_config
            config.parameter_overrides = {param_name: value}
            sim.set_config(config)

            result = sim.run()
            self.results.append({
                'parameter': param_name,
                'value': value,
                'result': result
            })

            if progress_callback:
                progress_callback(i + 1, n_total)

        return self.results

    def run_multi_sweep(
        self,
        param_configs: Dict[str, List[Any]],
        sim_config: SimulationConfig,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> List[Dict[str, Any]]:
        """运行多参数扫描（笛卡尔积）"""
        from itertools import product

        param_names = list(param_configs.keys())
        param_values_list = list(param_configs.values())
        combinations = list(product(*param_values_list))

        self.results = []
        n_total = len(combinations)

        for i, combination in enumerate(combinations):
            sim = Simulation(self.model)
            config = sim_config
            config.parameter_overrides = dict(zip(param_names, combination))
            sim.set_config(config)

            result = sim.run()
            self.results.append({
                'parameters': dict(zip(param_names, combination)),
                'result': result
            })

            if progress_callback:
                progress_callback(i + 1, n_total)

        return self.results


class PDESimulation:
    """PDE仿真类"""

    def __init__(self, model: Model):
        self.model = model
        self.result: Optional[Dict[str, Any]] = None
        self.status = SimulationStatus.IDLE

    def run(
        self,
        x_range: Tuple[float, float],
        t_range: Tuple[float, float],
        nx: int,
        nt: int,
        equation_type: str = 'heat',
        method: str = 'explicit',
        alpha: float = 0.01
    ) -> Dict[str, Any]:
        """运行PDE仿真"""
        self.status = SimulationStatus.RUNNING

        try:
            from ..core.expression_parser import ExpressionParser
            parser = ExpressionParser()

            ic = None
            if self.model.initial_conditions:
                ic_expr = list(self.model.initial_conditions.values())[0].value
                ic = lambda x: parser.evaluate_array(str(ic_expr), {'x': x})
            else:
                ic = lambda x: np.zeros_like(x)

            bc = {}
            for name, bc_item in self.model.boundary_conditions.items():
                bc[bc_item.location] = lambda t: float(parser.evaluate(str(bc_item.value), {'t': t}))

            solver = FiniteDifference(equation_type=equation_type)
            x_grid, t_grid, u = solver.solve(
                x_range, t_range, nx, nt, ic, bc, alpha=alpha, method=method
            )

            self.result = {
                'x_grid': x_grid,
                't_grid': t_grid,
                'solution': u,
                'status': SimulationStatus.COMPLETED
            }
            self.status = SimulationStatus.COMPLETED

        except Exception as e:
            self.status = SimulationStatus.ERROR
            self.result = {
                'error': str(e),
                'status': SimulationStatus.ERROR
            }

        return self.result
