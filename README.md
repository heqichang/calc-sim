# 🔬 科学计算与仿真平台

一个功能完整的科学计算与仿真平台，支持数值模拟、物理仿真、参数扫描和结果可视化。

## ✨ 功能特性

### 🧮 计算内核
- **数学表达式解析与求值** - 支持 SymPy 符号计算和 numexpr 快速求值
- **常微分方程（ODE）求解** - Euler / RK4 / RK45 自适应步长
- **偏微分方程（PDE）求解** - 有限差分法（显式/隐式/Crank-Nicolson）
- **线性代数运算** - 矩阵分解 / 特征值 / 线性方程组求解
- **数值积分** - 梯形法 / Simpson / 高斯求积 / 自适应求积
- **数值优化** - 梯度下降 / L-BFGS / Nelder-Mead / 共轭梯度
- **插值与拟合** - 线性 / 样条 / 最小二乘拟合
- **随机数生成与统计分布** - 支持多种概率分布

### 📐 模型定义
- **脚本式模型定义** - 使用 Python 代码定义方程和参数
- **参数声明** - 名称、类型、默认值、范围、单位
- **方程定义** - 微分方程、代数方程、约束条件
- **初始条件与边界条件** - 灵活配置
- **模型元信息** - 名称、描述、作者、引用、标签

### ⚡ 仿真执行
- **多种求解器** - 支持固定步长和自适应步长
- **仿真进度显示** - 实时进度条
- **仿真日志输出** - 详细的运行日志
- **仿真取消** - 支持中断长时间运行的仿真
- **参数扫描** - 自动扫描参数空间

### 📊 结果可视化
- **时间序列图** - 变量随时间变化曲线
- **相空间图** - 变量间关系曲线（2D/3D）
- **2D 等值线图** - Contour Plot
- **2D 热力图** - Heatmap
- **3D 曲面图** - 三维可视化
- **图表交互** - 缩放、平移、数据点查看
- **图表导出** - PNG / SVG / PDF / HTML
- **数据导出** - CSV / NumPy 格式

### 📁 项目管理
- **创建项目** - 组织你的仿真工作
- **项目列表** - 管理多个项目
- **项目内管理多个模型** - 一个项目包含多个模型
- **项目导入/导出** - ZIP 包格式，方便分享

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动应用

```bash
streamlit run app.py
```

应用将在浏览器中自动打开，地址通常是 `http://localhost:8501`

## 📖 使用指南

### 1. 创建项目

1. 进入「项目管理」页面
2. 输入项目名称和描述
3. 点击「创建项目」

### 2. 定义模型

#### 方式一：使用示例模型
1. 进入「模型定义」页面
2. 从下拉菜单选择一个示例模型（如洛伦兹吸引子）
3. 点击「加载示例」

#### 方式二：编写自定义模型
1. 在脚本编辑器中编写 Python 代码
2. 定义 `model_func(t, y, params)` 函数
3. 添加参数和初始条件

### 3. 执行仿真

1. 进入「仿真执行」页面
2. 配置时间范围和步长
3. 选择求解器（推荐 RK45）
4. 点击「执行仿真」

### 4. 查看结果

1. 进入「结果可视化」页面
2. 选择要查看的变量
3. 切换不同的图表类型
4. 导出数据或图表

## 📂 项目结构

```
calc-sim/
├── app.py                    # Streamlit Web 应用入口
├── requirements.txt          # Python 依赖
├── README.md                # 项目说明文档
└── calc_sim/                # 核心包
    ├── __init__.py
    ├── core/                # 计算内核
    │   ├── __init__.py
    │   ├── expression_parser.py   # 表达式解析
    │   ├── ode_solver.py         # ODE 求解器
    │   ├── pde_solver.py         # PDE 求解器
    │   ├── linear_algebra.py     # 线性代数
    │   ├── integration.py        # 数值积分
    │   ├── optimization.py       # 数值优化
    │   ├── interpolation.py      # 插值与拟合
    │   └── random.py             # 随机数生成
    ├── models/              # 模型定义
    │   └── __init__.py
    ├── simulation/          # 仿真执行
    │   └── __init__.py
    ├── visualization/       # 可视化
    │   └── __init__.py
    ├── projects/            # 项目管理
    │   └── __init__.py
    ├── sandbox/             # 代码沙箱
    │   └── __init__.py
    └── examples/            # 示例模型
        └── __init__.py
```

## 🧪 示例模型

平台内置了多个经典模型供学习和测试：

1. **洛伦兹吸引子** - 经典混沌系统
2. **单摆** - 简单力学系统
3. **SIR 传染病模型** - 流行病学模型
4. **热传导方程** - PDE 示例
5. **简谐振子** - 振动系统
6. **捕食者-猎物模型** - Lotka-Volterra 方程
7. **反应扩散模型** - 化学系统

## 🔧 API 示例

### 基本使用

```python
from calc_sim.models import Model, Parameter, InitialCondition
from calc_sim.simulation import Simulation, SimulationConfig

# 创建模型
model = Model(name="我的模型")
model.add_parameter(Parameter(name="a", default_value=1.0))
model.set_script("""
import numpy as np
def model_func(t, y, params):
    a = params.get('a', 1.0)
    return np.array([-a * y[0]])
""")
model.add_initial_condition(InitialCondition(variable="x", value=1.0))
model.state_variables = ["x"]

# 运行仿真
sim = Simulation(model)
config = SimulationConfig(t_start=0, t_end=10, dt=0.01, solver_method="rk45")
sim.set_config(config)
result = sim.run()

# 查看结果
print(f"完成步数: {result.n_steps}")
print(f"最终值: {result.y[-1]}")
```

### 可视化

```python
from calc_sim.visualization import Visualizer, PlotConfig

fig = Visualizer.plot_time_series(
    result,
    variables=["x"],
    config=PlotConfig(title="结果", x_label="时间", y_label="x")
)
fig.show()
```

## 🛡️ 安全说明

平台包含代码执行沙箱，用于安全执行用户提供的 Python 脚本：

- 使用 RestrictedPython 限制危险操作
- 禁止文件系统访问
- 禁止网络访问
- 只允许安全的内置函数

## 📚 技术栈

- **语言**: Python 3.9+
- **Web 框架**: Streamlit
- **数值计算**: NumPy, SciPy
- **符号计算**: SymPy
- **快速求值**: numexpr
- **可视化**: Plotly, Matplotlib
- **数据处理**: Pandas
- **代码沙箱**: RestrictedPython

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 📞 联系方式

如有问题或建议，请通过 Issue 联系我们。
