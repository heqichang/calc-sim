"""模型定义模块"""

from __future__ import annotations

import numpy as np
from typing import Dict, Any, List, Optional, Union, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
import yaml


class ParameterType(str, Enum):
    """参数类型"""
    FLOAT = "float"
    INT = "int"
    STRING = "string"
    BOOLEAN = "boolean"
    ARRAY = "array"


class EquationType(str, Enum):
    """方程类型"""
    ODE = "ode"
    ALGEBRAIC = "algebraic"
    PDE = "pde"
    CONSTRAINT = "constraint"


@dataclass
class Parameter:
    """参数定义"""
    name: str
    type: ParameterType = ParameterType.FLOAT
    default_value: Any = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    unit: str = ""
    description: str = ""

    def validate(self, value: Any) -> bool:
        """验证参数值"""
        if self.type == ParameterType.FLOAT:
            if not isinstance(value, (int, float)):
                return False
            if self.min_value is not None and value < self.min_value:
                return False
            if self.max_value is not None and value > self.max_value:
                return False
        elif self.type == ParameterType.INT:
            if not isinstance(value, int):
                return False
            if self.min_value is not None and value < self.min_value:
                return False
            if self.max_value is not None and value > self.max_value:
                return False
        elif self.type == ParameterType.BOOLEAN:
            if not isinstance(value, bool):
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'type': self.type.value,
            'default_value': self.default_value,
            'min_value': self.min_value,
            'max_value': self.max_value,
            'unit': self.unit,
            'description': self.description
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Parameter':
        return cls(
            name=data['name'],
            type=ParameterType(data.get('type', 'float')),
            default_value=data.get('default_value'),
            min_value=data.get('min_value'),
            max_value=data.get('max_value'),
            unit=data.get('unit', ''),
            description=data.get('description', '')
        )


@dataclass
class Equation:
    """方程定义"""
    name: str
    type: EquationType
    expression: str
    variables: List[str] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'type': self.type.value,
            'expression': self.expression,
            'variables': self.variables,
            'description': self.description
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Equation':
        return cls(
            name=data['name'],
            type=EquationType(data.get('type', 'ode')),
            expression=data['expression'],
            variables=data.get('variables', []),
            description=data.get('description', '')
        )


@dataclass
class InitialCondition:
    """初始条件"""
    variable: str
    value: Union[float, str, Callable]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'variable': self.variable,
            'value': str(self.value) if callable(self.value) else self.value
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'InitialCondition':
        return cls(
            variable=data['variable'],
            value=data['value']
        )


@dataclass
class BoundaryCondition:
    """边界条件"""
    name: str
    type: str
    location: str
    value: Union[float, str, Callable]
    variable: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'type': self.type,
            'location': self.location,
            'value': str(self.value) if callable(self.value) else self.value,
            'variable': self.variable
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BoundaryCondition':
        return cls(
            name=data['name'],
            type=data['type'],
            location=data['location'],
            value=data['value'],
            variable=data.get('variable', '')
        )


@dataclass
class ModelMetadata:
    """模型元信息"""
    name: str = ""
    description: str = ""
    author: str = ""
    version: str = "1.0"
    created: str = ""
    modified: str = ""
    references: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'description': self.description,
            'author': self.author,
            'version': self.version,
            'created': self.created,
            'modified': self.modified,
            'references': self.references,
            'tags': self.tags
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelMetadata':
        return cls(
            name=data.get('name', ''),
            description=data.get('description', ''),
            author=data.get('author', ''),
            version=data.get('version', '1.0'),
            created=data.get('created', ''),
            modified=data.get('modified', ''),
            references=data.get('references', []),
            tags=data.get('tags', [])
        )


class Model:
    """模型类"""

    def __init__(self, name: str = ""):
        self.metadata = ModelMetadata(name=name)
        self.parameters: Dict[str, Parameter] = {}
        self.equations: Dict[str, Equation] = {}
        self.initial_conditions: Dict[str, InitialCondition] = {}
        self.boundary_conditions: Dict[str, BoundaryCondition] = {}
        self.state_variables: List[str] = []
        self.output_variables: List[str] = []
        self.script_code: str = ""
        self._compiled_func: Optional[Callable] = None

    def add_parameter(self, parameter: Parameter):
        """添加参数"""
        self.parameters[parameter.name] = parameter

    def add_equation(self, equation: Equation):
        """添加方程"""
        self.equations[equation.name] = equation

    def add_initial_condition(self, ic: InitialCondition):
        """添加初始条件"""
        self.initial_conditions[ic.variable] = ic

    def add_boundary_condition(self, bc: BoundaryCondition):
        """添加边界条件"""
        self.boundary_conditions[bc.name] = bc

    def get_parameter_value(self, name: str, overrides: Optional[Dict[str, Any]] = None) -> Any:
        """获取参数值"""
        if overrides and name in overrides:
            return overrides[name]
        if name in self.parameters:
            return self.parameters[name].default_value
        raise KeyError(f"参数 {name} 不存在")

    def get_initial_values(self, overrides: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """获取初始值数组"""
        values = []
        for var in self.state_variables:
            if var in self.initial_conditions:
                ic = self.initial_conditions[var]
                val = ic.value
                if callable(val):
                    val = val()
                values.append(float(val))
            elif overrides and var in overrides:
                values.append(float(overrides[var]))
            else:
                values.append(0.0)
        return np.array(values)

    def set_script(self, code: str):
        """设置脚本代码"""
        self.script_code = code

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'metadata': self.metadata.to_dict(),
            'parameters': {k: v.to_dict() for k, v in self.parameters.items()},
            'equations': {k: v.to_dict() for k, v in self.equations.items()},
            'initial_conditions': {k: v.to_dict() for k, v in self.initial_conditions.items()},
            'boundary_conditions': {k: v.to_dict() for k, v in self.boundary_conditions.items()},
            'state_variables': self.state_variables,
            'output_variables': self.output_variables,
            'script_code': self.script_code
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Model':
        """从字典创建模型"""
        model = cls()
        model.metadata = ModelMetadata.from_dict(data.get('metadata', {}))
        model.parameters = {k: Parameter.from_dict(v) for k, v in data.get('parameters', {}).items()}
        model.equations = {k: Equation.from_dict(v) for k, v in data.get('equations', {}).items()}
        model.initial_conditions = {k: InitialCondition.from_dict(v) for k, v in data.get('initial_conditions', {}).items()}
        model.boundary_conditions = {k: BoundaryCondition.from_dict(v) for k, v in data.get('boundary_conditions', {}).items()}
        model.state_variables = data.get('state_variables', [])
        model.output_variables = data.get('output_variables', [])
        model.script_code = data.get('script_code', '')
        return model

    def save_yaml(self, filepath: str):
        """保存为YAML文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)

    @classmethod
    def load_yaml(cls, filepath: str) -> 'Model':
        """从YAML文件加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    def validate(self) -> Tuple[bool, List[str]]:
        """验证模型定义"""
        errors = []

        if not self.state_variables:
            errors.append("没有定义状态变量")

        for var in self.state_variables:
            if var not in self.initial_conditions:
                errors.append(f"状态变量 {var} 没有初始条件")

        if not self.equations:
            errors.append("没有定义方程")

        return len(errors) == 0, errors

    def __repr__(self) -> str:
        return f"Model(name='{self.metadata.name}', parameters={len(self.parameters)}, equations={len(self.equations)})"
