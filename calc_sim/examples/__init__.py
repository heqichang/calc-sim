"""示例模型库"""

from ..models import Model, Parameter, Equation, InitialCondition, BoundaryCondition, ParameterType, EquationType
from typing import Dict


def create_lorenz_model() -> Model:
    """创建洛伦兹吸引子模型"""
    model = Model(name="洛伦兹吸引子")

    model.metadata.description = "经典的混沌系统洛伦兹吸引子"
    model.metadata.author = "系统内置"
    model.metadata.tags = ["混沌", "ODE", "经典系统"]

    model.add_parameter(Parameter(
        name="sigma", type=ParameterType.FLOAT, default_value=10.0,
        description="普朗特数", unit=""
    ))
    model.add_parameter(Parameter(
        name="rho", type=ParameterType.FLOAT, default_value=28.0,
        description="瑞利数", unit=""
    ))
    model.add_parameter(Parameter(
        name="beta", type=ParameterType.FLOAT, default_value=8.0/3.0,
        description="几何参数", unit=""
    ))

    model.state_variables = ["x", "y", "z"]
    model.output_variables = []

    model.set_script("""
import numpy as np

def model_func(t, y, params):
    x, y, z = y
    sigma = params.get('sigma', 10.0)
    rho = params.get('rho', 28.0)
    beta = params.get('beta', 8/3)
    
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    
    return np.array([dx, dy, dz])
""")

    model.add_initial_condition(InitialCondition(variable="x", value=1.0))
    model.add_initial_condition(InitialCondition(variable="y", value=1.0))
    model.add_initial_condition(InitialCondition(variable="z", value=1.0))

    return model


def create_pendulum_model() -> Model:
    """创建单摆模型"""
    model = Model(name="单摆")

    model.metadata.description = "简单单摆的运动方程"
    model.metadata.author = "系统内置"
    model.metadata.tags = ["力学", "ODE", "周期运动"]

    model.add_parameter(Parameter(
        name="g", type=ParameterType.FLOAT, default_value=9.81,
        description="重力加速度", unit="m/s²"
    ))
    model.add_parameter(Parameter(
        name="L", type=ParameterType.FLOAT, default_value=1.0,
        description="摆长", unit="m"
    ))
    model.add_parameter(Parameter(
        name="b", type=ParameterType.FLOAT, default_value=0.1,
        description="阻尼系数", unit=""
    ))

    model.state_variables = ["theta", "omega"]
    model.output_variables = []

    model.set_script("""
import numpy as np

def model_func(t, y, params):
    theta, omega = y
    g = params.get('g', 9.81)
    L = params.get('L', 1.0)
    b = params.get('b', 0.1)
    
    dtheta = omega
    domega = -b * omega - (g / L) * np.sin(theta)
    
    return np.array([dtheta, domega])
""")

    model.add_initial_condition(InitialCondition(variable="theta", value=0.5))
    model.add_initial_condition(InitialCondition(variable="omega", value=0.0))

    return model


def create_sir_model() -> Model:
    """创建SIR传染病模型"""
    model = Model(name="SIR传染病模型")

    model.metadata.description = "经典的SIR传染病传播模型"
    model.metadata.author = "系统内置"
    model.metadata.tags = ["流行病学", "ODE", "系统动力学"]

    model.add_parameter(Parameter(
        name="beta", type=ParameterType.FLOAT, default_value=0.3,
        description="传染率", unit=""
    ))
    model.add_parameter(Parameter(
        name="gamma", type=ParameterType.FLOAT, default_value=0.1,
        description="恢复率", unit=""
    ))
    model.add_parameter(Parameter(
        name="N", type=ParameterType.FLOAT, default_value=1000.0,
        description="总人口", unit=""
    ))

    model.state_variables = ["S", "I", "R"]
    model.output_variables = []

    model.set_script("""
import numpy as np

def model_func(t, y, params):
    S, I, R = y
    beta = params.get('beta', 0.3)
    gamma = params.get('gamma', 0.1)
    N = params.get('N', 1000.0)
    
    dS = -beta * S * I / N
    dI = beta * S * I / N - gamma * I
    dR = gamma * I
    
    return np.array([dS, dI, dR])
""")

    model.add_initial_condition(InitialCondition(variable="S", value=990.0))
    model.add_initial_condition(InitialCondition(variable="I", value=10.0))
    model.add_initial_condition(InitialCondition(variable="R", value=0.0))

    return model


def create_heat_equation_model() -> Model:
    """创建热传导方程模型"""
    model = Model(name="热传导方程")

    model.metadata.description = "一维热传导方程"
    model.metadata.author = "系统内置"
    model.metadata.tags = ["PDE", "热传导", "有限差分"]

    model.add_parameter(Parameter(
        name="alpha", type=ParameterType.FLOAT, default_value=0.01,
        description="热扩散系数", unit=""
    ))

    model.state_variables = ["u"]
    model.output_variables = []

    model.add_initial_condition(InitialCondition(variable="u", value="sin(pi * x)"))

    model.add_boundary_condition(BoundaryCondition(
        name="left_bc", type="dirichlet", location="left", value=0.0, variable="u"
    ))
    model.add_boundary_condition(BoundaryCondition(
        name="right_bc", type="dirichlet", location="right", value=0.0, variable="u"
    ))

    return model


def create_oscillator_model() -> Model:
    """创建简谐振子模型"""
    model = Model(name="简谐振子")

    model.metadata.description = "简谐振动的运动方程"
    model.metadata.author = "系统内置"
    model.metadata.tags = ["力学", "ODE", "振动"]

    model.add_parameter(Parameter(
        name="omega0", type=ParameterType.FLOAT, default_value=2.0,
        description="固有角频率", unit="rad/s"
    ))
    model.add_parameter(Parameter(
        name="zeta", type=ParameterType.FLOAT, default_value=0.1,
        description="阻尼比", unit=""
    ))

    model.state_variables = ["x", "v"]
    model.output_variables = []

    model.set_script("""
import numpy as np

def model_func(t, y, params):
    x, v = y
    omega0 = params.get('omega0', 2.0)
    zeta = params.get('zeta', 0.1)
    
    dx = v
    dv = -2 * zeta * omega0 * v - omega0**2 * x
    
    return np.array([dx, dv])
""")

    model.add_initial_condition(InitialCondition(variable="x", value=1.0))
    model.add_initial_condition(InitialCondition(variable="v", value=0.0))

    return model


def create_predator_prey_model() -> Model:
    """创建捕食者-猎物模型（Lotka-Volterra）"""
    model = Model(name="捕食者-猎物模型")

    model.metadata.description = "经典的Lotka-Volterra捕食者-猎物模型"
    model.metadata.author = "系统内置"
    model.metadata.tags = ["生态学", "ODE", "系统动力学"]

    model.add_parameter(Parameter(
        name="a", type=ParameterType.FLOAT, default_value=1.0,
        description="猎物增长率", unit=""
    ))
    model.add_parameter(Parameter(
        name="b", type=ParameterType.FLOAT, default_value=0.1,
        description="捕食效率", unit=""
    ))
    model.add_parameter(Parameter(
        name="c", type=ParameterType.FLOAT, default_value=0.5,
        description="捕食者死亡率", unit=""
    ))
    model.add_parameter(Parameter(
        name="d", type=ParameterType.FLOAT, default_value=0.02,
        description="捕食者转化率", unit=""
    ))

    model.state_variables = ["prey", "predator"]
    model.output_variables = []

    model.set_script("""
import numpy as np

def model_func(t, y, params):
    prey, predator = y
    a = params.get('a', 1.0)
    b = params.get('b', 0.1)
    c = params.get('c', 0.5)
    d = params.get('d', 0.02)
    
    dprey = a * prey - b * prey * predator
    dpredator = -c * predator + d * prey * predator
    
    return np.array([dprey, dpredator])
""")

    model.add_initial_condition(InitialCondition(variable="prey", value=40.0))
    model.add_initial_condition(InitialCondition(variable="predator", value=9.0))

    return model


def create_reaction_diffusion_model() -> Model:
    """创建反应扩散模型"""
    model = Model(name="反应扩散模型")

    model.metadata.description = "简单的反应扩散系统"
    model.metadata.author = "系统内置"
    model.metadata.tags = ["PDE", "化学", "图案形成"]

    model.add_parameter(Parameter(
        name="Da", type=ParameterType.FLOAT, default_value=1.0,
        description="A的扩散系数", unit=""
    ))
    model.add_parameter(Parameter(
        name="Db", type=ParameterType.FLOAT, default_value=0.5,
        description="B的扩散系数", unit=""
    ))
    model.add_parameter(Parameter(
        name="f", type=ParameterType.FLOAT, default_value=0.055,
        description="进料速率", unit=""
    ))
    model.add_parameter(Parameter(
        name="k", type=ParameterType.FLOAT, default_value=0.062,
        description="清除速率", unit=""
    ))

    model.state_variables = ["A", "B"]
    model.output_variables = []

    return model


EXAMPLE_MODELS: Dict[str, callable] = {
    "洛伦兹吸引子": create_lorenz_model,
    "单摆": create_pendulum_model,
    "SIR传染病模型": create_sir_model,
    "热传导方程": create_heat_equation_model,
    "简谐振子": create_oscillator_model,
    "捕食者-猎物模型": create_predator_prey_model,
    "反应扩散模型": create_reaction_diffusion_model,
}


def get_example_model(name: str) -> Model:
    """获取示例模型"""
    if name in EXAMPLE_MODELS:
        return EXAMPLE_MODELS[name]()
    raise ValueError(f"未知的示例模型: {name}")


def list_example_models() -> list:
    """列出所有示例模型"""
    return list(EXAMPLE_MODELS.keys())
