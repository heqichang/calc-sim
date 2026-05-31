"""科学计算与仿真平台 - Streamlit Web 界面"""

import streamlit as st
import numpy as np
import pandas as pd
import io
import zipfile
import time
from datetime import datetime

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calc_sim.models import Model, Parameter, Equation, InitialCondition, BoundaryCondition, ParameterType, EquationType
from calc_sim.simulation import Simulation, SimulationConfig, SimulationStatus, ParameterSweep, PDESimulation
from calc_sim.visualization import Visualizer, PlotConfig, DataExporter
from calc_sim.projects import ProjectManager
from calc_sim.examples import list_example_models, get_example_model
from calc_sim.core.expression_parser import ExpressionParser
from calc_sim.core.linear_algebra import LinearAlgebra
from calc_sim.core.integration import integrate
from calc_sim.core.optimization import minimize
from calc_sim.core.interpolation import interpolate
from calc_sim.core.random import RandomGenerator, Statistics


st.set_page_config(
    page_title="科学计算与仿真平台",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1e88e5;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #3949ab;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #e8f5e9;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff8e1;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


if 'project_manager' not in st.session_state:
    st.session_state.project_manager = ProjectManager()
if 'current_project' not in st.session_state:
    st.session_state.current_project = None
if 'current_model' not in st.session_state:
    st.session_state.current_model = None
if 'simulation_result' not in st.session_state:
    st.session_state.simulation_result = None
if 'simulation' not in st.session_state:
    st.session_state.simulation = None
if 'active_tab' not in st.session_state:
    st.session_state.active_tab = "项目管理"


def sidebar_navigation():
    """侧边栏导航"""
    st.sidebar.markdown("## 🧭 导航")

    tabs = ["项目管理", "模型定义", "仿真执行", "结果可视化", "数学计算", "参数扫描", "PDE 仿真", "帮助"]
    st.session_state.active_tab = st.sidebar.radio("", tabs, label_visibility="collapsed")

    st.sidebar.markdown("---")
    st.sidebar.markdown("## ⚙️ 系统信息")
    st.sidebar.info("版本: 0.1.0")
    st.sidebar.info("工作目录: " + os.getcwd())


def project_management_tab():
    """项目管理标签页"""
    st.markdown('<div class="main-header">📁 项目管理</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="sub-header">创建新项目</div>', unsafe_allow_html=True)
        with st.form("create_project_form"):
            project_name = st.text_input("项目名称", value="")
            project_desc = st.text_area("项目描述", value="", height=100)
            project_tags = st.text_input("标签（用逗号分隔）", value="")

            submit = st.form_submit_button("创建项目", use_container_width=True)
            if submit and project_name:
                tags = [t.strip() for t in project_tags.split(',') if t.strip()]
                project = st.session_state.project_manager.create_project(
                    project_name, project_desc, tags
                )
                st.success(f"✅ 项目创建成功: {project.name} (ID: {project.id})")
                st.session_state.current_project = project

    with col2:
        st.markdown('<div class="sub-header">导入项目</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("选择项目 ZIP 包", type="zip")
        if uploaded_file is not None:
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            try:
                project = st.session_state.project_manager.import_project(tmp_path)
                if project:
                    st.success(f"✅ 项目导入成功: {project.name}")
                    st.session_state.current_project = project
            finally:
                os.unlink(tmp_path)

    st.markdown("---")
    st.markdown('<div class="sub-header">项目列表</div>', unsafe_allow_html=True)

    projects = st.session_state.project_manager.list_projects()

    if projects:
        for project in projects:
            with st.expander(f"📋 {project.name} (创建于: {project.created_at[:10]})"):
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.write(f"**描述**: {project.description}")
                    st.write(f"**模型**: {len(project.models)} 个")
                    if project.tags:
                        st.write(f"**标签**: {', '.join(project.tags)}")
                with col2:
                    if st.button("打开", key=f"open_{project.id}", use_container_width=True):
                        st.session_state.current_project = project
                        st.success(f"已打开项目: {project.name}")
                with col3:
                    if st.button("删除", key=f"del_{project.id}", use_container_width=True):
                        if st.session_state.project_manager.delete_project(project.id):
                            st.warning(f"已删除项目: {project.name}")
                            if st.session_state.current_project and st.session_state.current_project.id == project.id:
                                st.session_state.current_project = None
                            st.rerun()

                if st.session_state.current_project and st.session_state.current_project.id == project.id:
                    st.info("✅ 当前选中项目")

                    with st.expander("模型列表"):
                        models = st.session_state.project_manager.list_models(project.id)
                        if models:
                            for model_name in models:
                                col1, col2, col3 = st.columns([2, 1, 1])
                                with col1:
                                    st.write(f"📐 {model_name}")
                                with col2:
                                    if st.button("加载", key=f"load_model_{model_name}", use_container_width=True):
                                        model = st.session_state.project_manager.load_model(project.id, model_name)
                                        st.session_state.current_model = model
                                        st.success(f"已加载模型: {model_name}")
                                with col3:
                                    if st.button("删除", key=f"del_model_{model_name}", use_container_width=True):
                                        if st.session_state.project_manager.delete_model(project.id, model_name):
                                            st.warning(f"已删除模型: {model_name}")
                                            st.rerun()
                        else:
                            st.info("暂无模型")

                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("导出项目", key=f"export_{project.id}", use_container_width=True):
                            import tempfile
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as tmp:
                                tmp_path = tmp.name
                            if st.session_state.project_manager.export_project(project.id, tmp_path):
                                with open(tmp_path, 'rb') as f:
                                    st.download_button(
                                        "下载 ZIP",
                                        f.read(),
                                        f"{project.name}.zip",
                                        "application/zip",
                                        key=f"download_{project.id}"
                                    )
                                os.unlink(tmp_path)
                    with col2:
                        if st.button("复制项目", key=f"dup_{project.id}", use_container_width=True):
                            new_project = st.session_state.project_manager.duplicate_project(
                                project.id, f"{project.name} (副本)"
                            )
                            if new_project:
                                st.success(f"已创建副本: {new_project.name}")
                                st.rerun()
    else:
        st.info("暂无项目，请创建一个新项目")

    if st.session_state.current_project:
        st.markdown("---")
        st.markdown('<div class="success-box">✅ 当前项目: ' + st.session_state.current_project.name + '</div>', unsafe_allow_html=True)


def model_definition_tab():
    """模型定义标签页"""
    st.markdown('<div class="main-header">📐 模型定义</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<div class="sub-header">加载示例模型</div>', unsafe_allow_html=True)
        example_names = list_example_models()
        selected_example = st.selectbox("选择示例模型", [""] + example_names)
        if selected_example and st.button("加载示例", use_container_width=True):
            st.session_state.current_model = get_example_model(selected_example)
            st.success(f"已加载模型: {selected_example}")

        st.markdown("---")
        st.markdown('<div class="sub-header">模型基本信息</div>', unsafe_allow_html=True)
        model_name = st.text_input("模型名称", value=st.session_state.current_model.metadata.name if st.session_state.current_model else "")
        model_desc = st.text_area("模型描述", value=st.session_state.current_model.metadata.description if st.session_state.current_model else "", height=100)
        model_author = st.text_input("作者", value=st.session_state.current_model.metadata.author if st.session_state.current_model else "")
        model_tags = st.text_input("标签（用逗号分隔）", value=",".join(st.session_state.current_model.metadata.tags) if st.session_state.current_model else "")

    with col2:
        st.markdown('<div class="sub-header">脚本式模型定义</div>', unsafe_allow_html=True)
        default_code = st.session_state.current_model.script_code if st.session_state.current_model else '''import numpy as np

def model_func(t, y, params):
    # 在这里定义模型的微分方程
    # y 是状态变量数组
    # params 是参数字典
    # 返回状态变量的导数数组

    # 示例：洛伦兹吸引子
    x, y, z = y
    sigma = params.get('sigma', 10.0)
    rho = params.get('rho', 28.0)
    beta = params.get('beta', 8/3)

    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z

    return np.array([dx, dy, dz])
'''

        model_code = st.text_area("Python 脚本代码", value=default_code, height=300)

        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("🔄 新建模型", use_container_width=True):
                st.session_state.current_model = Model()
                st.success("已创建新模型")
        with col2:
            if st.button("💾 保存模型", use_container_width=True) and st.session_state.current_project:
                if st.session_state.current_model is None:
                    st.session_state.current_model = Model()
                st.session_state.current_model.metadata.name = model_name
                st.session_state.current_model.metadata.description = model_desc
                st.session_state.current_model.metadata.author = model_author
                st.session_state.current_model.metadata.tags = [t.strip() for t in model_tags.split(',') if t.strip()]
                st.session_state.current_model.set_script(model_code)
                st.session_state.project_manager.save_model(
                    st.session_state.current_project.id,
                    st.session_state.current_model
                )
                st.success("模型已保存")
        with col3:
            if st.button("🧪 验证模型", use_container_width=True) and st.session_state.current_model:
                is_valid, errors = st.session_state.current_model.validate()
                if is_valid:
                    st.success("✅ 模型验证通过")
                else:
                    st.error("❌ 模型验证失败:\n" + "\n".join(errors))

    if st.session_state.current_model:
        st.markdown("---")
        st.markdown('<div class="sub-header">参数定义</div>', unsafe_allow_html=True)

        params_df = pd.DataFrame([
            {
                "名称": p.name,
                "类型": p.type.value,
                "默认值": p.default_value,
                "最小值": p.min_value,
                "最大值": p.max_value,
                "单位": p.unit,
                "描述": p.description
            }
            for p in st.session_state.current_model.parameters.values()
        ])

        if not params_df.empty:
            st.dataframe(params_df, use_container_width=True)

        with st.expander("添加参数"):
            with st.form("add_param_form"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    param_name = st.text_input("参数名称")
                    param_type = st.selectbox("类型", [t.value for t in ParameterType])
                with col2:
                    param_default = st.text_input("默认值")
                    param_min = st.text_input("最小值（可选）")
                    param_max = st.text_input("最大值（可选）")
                with col3:
                    param_unit = st.text_input("单位（可选）")
                    param_desc = st.text_input("描述（可选）")

                if st.form_submit_button("添加参数"):
                    try:
                        default_val = float(param_default) if param_type == 'float' else int(param_default)
                        min_val = float(param_min) if param_min else None
                        max_val = float(param_max) if param_max else None
                        param = Parameter(
                            name=param_name,
                            type=ParameterType(param_type),
                            default_value=default_val,
                            min_value=min_val,
                            max_value=max_val,
                            unit=param_unit,
                            description=param_desc
                        )
                        st.session_state.current_model.add_parameter(param)
                        st.success(f"已添加参数: {param_name}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"添加参数失败: {e}")

        st.markdown("---")
        st.markdown('<div class="sub-header">状态变量与初始条件</div>', unsafe_allow_html=True)

        state_vars = st.text_input(
            "状态变量（用逗号分隔）",
            value=",".join(st.session_state.current_model.state_variables)
        )
        if st.button("设置状态变量"):
            st.session_state.current_model.state_variables = [v.strip() for v in state_vars.split(',') if v.strip()]
            st.success("状态变量已更新")

        if st.session_state.current_model.state_variables:
            cols = st.columns(len(st.session_state.current_model.state_variables))
            for i, var in enumerate(st.session_state.current_model.state_variables):
                with cols[i]:
                    default_ic = 0.0
                    if var in st.session_state.current_model.initial_conditions:
                        ic = st.session_state.current_model.initial_conditions[var]
                        default_ic = ic.value if not callable(ic.value) else 0.0
                    ic_value = st.number_input(f"{var}(0)", value=float(default_ic), step=0.1, key=f"ic_{var}")
                    if st.button(f"设置 {var}", key=f"set_ic_{var}"):
                        st.session_state.current_model.add_initial_condition(
                            InitialCondition(variable=var, value=ic_value)
                        )
                        st.success(f"已设置初始条件: {var} = {ic_value}")


def simulation_tab():
    """仿真执行标签页"""
    st.markdown('<div class="main-header">⚡ 仿真执行</div>', unsafe_allow_html=True)

    if not st.session_state.current_model:
        st.warning("⚠️ 请先在「模型定义」页面加载或创建模型")
        return

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<div class="sub-header">仿真配置</div>', unsafe_allow_html=True)
        with st.form("sim_config_form"):
            t_start = st.number_input("起始时间", value=0.0, step=1.0)
            t_end = st.number_input("结束时间", value=50.0, step=1.0)
            dt = st.number_input("时间步长", value=0.01, step=0.001, format="%.4f")

            solver_method = st.selectbox(
                "求解器",
                ["rk45", "rk4", "euler"],
                format_func=lambda x: {
                    "euler": "欧拉法 (Euler)",
                    "rk4": "四阶龙格-库塔 (RK4)",
                    "rk45": "自适应步长 (RK45)"
                }[x]
            )

            st.markdown("**参数覆盖**")
            param_overrides = {}
            for name, param in st.session_state.current_model.parameters.items():
                val = st.number_input(
                    f"{name} ({param.unit})",
                    value=float(param.default_value),
                    step=0.1,
                    key=f"param_{name}"
                )
                param_overrides[name] = val

            run_sim = st.form_submit_button("🚀 执行仿真", use_container_width=True)

        cancel_sim = st.button("⛔ 取消仿真", use_container_width=True)

    with col2:
        st.markdown('<div class="sub-header">仿真结果</div>', unsafe_allow_html=True)

        if run_sim:
            sim = Simulation(st.session_state.current_model)
            sim_config = SimulationConfig(
                t_start=t_start,
                t_end=t_end,
                dt=dt,
                solver_method=solver_method,
                parameter_overrides=param_overrides
            )
            sim.set_config(sim_config)
            st.session_state.simulation = sim

            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_callback(progress):
                progress_bar.progress(min(int(progress.percentage), 100))
                status_text.text(f"仿真进度: {progress.percentage:.1f}% - 时间: {progress.current_time:.2f}/{sim_config.t_end}")

            with st.spinner("正在执行仿真..."):
                result = sim.run(progress_callback=progress_callback)
                st.session_state.simulation_result = result

            progress_bar.progress(100)

            if result.status == SimulationStatus.COMPLETED:
                st.success(f"✅ 仿真完成！耗时: {result.end_time - result.start_time:.2f}秒, 步数: {result.n_steps}")
            elif result.status == SimulationStatus.CANCELLED:
                st.warning("⚠️ 仿真已取消")
            elif result.status == SimulationStatus.ERROR:
                st.error(f"❌ 仿真错误: {result.error_message}")

        if cancel_sim and st.session_state.simulation:
            st.session_state.simulation.cancel()
            st.warning("已发送取消信号")

        if st.session_state.simulation_result:
            result = st.session_state.simulation_result

            if result.status == SimulationStatus.COMPLETED:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("步数", result.n_steps)
                with col2:
                    st.metric("耗时", f"{result.end_time - result.start_time:.2f}s")
                with col3:
                    st.metric("变量数", len(result.variable_names))

                st.markdown("**变量选择**")
                selected_vars = st.multiselect(
                    "选择要显示的变量",
                    result.variable_names,
                    default=result.variable_names[:min(3, len(result.variable_names))]
                )

                if selected_vars:
                    plot_config = PlotConfig(
                        title="时间序列",
                        x_label="时间 t",
                        y_label="值",
                        width=800,
                        height=500
                    )
                    fig = Visualizer.plot_time_series(result, selected_vars, plot_config)
                    st.plotly_chart(fig, use_container_width=True)

                with st.expander("查看日志"):
                    for log in result.logs:
                        st.text(log)

                st.markdown("---")
                st.markdown("**数据导出**")
                col1, col2, col3 = st.columns(3)
                with col1:
                    csv_data = io.StringIO()
                    df = pd.DataFrame(result.y, columns=result.variable_names)
                    df.insert(0, 't', result.t)
                    df.to_csv(csv_data, index=False)
                    st.download_button(
                        "📄 导出 CSV",
                        csv_data.getvalue(),
                        "simulation_result.csv",
                        "text/csv",
                        use_container_width=True
                    )
                with col2:
                    npz_buffer = io.BytesIO()
                    np.savez(npz_buffer, t=result.t, y=result.y, variable_names=result.variable_names)
                    st.download_button(
                        "💾 导出 NumPy",
                        npz_buffer.getvalue(),
                        "simulation_result.npz",
                        use_container_width=True
                    )
                with col3:
                    fig = Visualizer.plot_time_series(result, selected_vars if selected_vars else result.variable_names)
                    html_data = Visualizer.export_figure(fig, 'html')
                    st.download_button(
                        "📊 导出图表",
                        html_data,
                        "plot.html",
                        "text/html",
                        use_container_width=True
                    )


def visualization_tab():
    """结果可视化标签页"""
    st.markdown('<div class="main-header">📊 结果可视化</div>', unsafe_allow_html=True)

    if not st.session_state.simulation_result:
        st.warning("⚠️ 请先在「仿真执行」页面运行仿真")
        return

    result = st.session_state.simulation_result

    tab1, tab2, tab3, tab4 = st.tabs(["时间序列", "相空间", "PDE可视化", "统计分析"])

    with tab1:
        st.markdown('<div class="sub-header">时间序列图</div>', unsafe_allow_html=True)
        selected_vars = st.multiselect(
            "选择变量",
            result.variable_names,
            default=result.variable_names[:min(3, len(result.variable_names))],
            key="ts_vars"
        )

        if selected_vars:
            col1, col2 = st.columns(2)
            with col1:
                plot_title = st.text_input("图表标题", value="时间序列", key="ts_title")
            with col2:
                y_label = st.text_input("Y轴标签", value="值", key="ts_ylabel")

            config = PlotConfig(title=plot_title, x_label="时间 t", y_label=y_label, width=900, height=600)
            fig = Visualizer.plot_time_series(result, selected_vars, config)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown('<div class="sub-header">相空间图</div>', unsafe_allow_html=True)

        if len(result.variable_names) >= 2:
            col1, col2, col3 = st.columns(3)
            with col1:
                x_var = st.selectbox("X轴变量", result.variable_names, key="phase_x")
            with col2:
                y_var = st.selectbox("Y轴变量", result.variable_names, index=1 if len(result.variable_names) > 1 else 0, key="phase_y")
            with col3:
                z_var_options = ["无"] + result.variable_names
                z_var = st.selectbox("Z轴变量（3D）", z_var_options, key="phase_z")

            plot_title = st.text_input("图表标题", value=f"相空间: {x_var} vs {y_var}", key="phase_title")
            config = PlotConfig(title=plot_title, x_label=x_var, y_label=y_var, width=800, height=600)

            z = z_var if z_var != "无" else None
            fig = Visualizer.plot_phase_space(result, x_var, y_var, z, config)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("相空间图需要至少2个状态变量")

    with tab3:
        st.markdown('<div class="sub-header">PDE可视化</div>', unsafe_allow_html=True)
        st.info("请在「PDE仿真」页面运行PDE仿真后查看结果")

    with tab4:
        st.markdown('<div class="sub-header">统计分析</div>', unsafe_allow_html=True)
        selected_var = st.selectbox("选择变量", result.variable_names, key="stat_var")

        if selected_var:
            idx = result.variable_names.index(selected_var)
            data = result.y[:, idx]

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("均值", f"{np.mean(data):.4f}")
                st.metric("中位数", f"{np.median(data):.4f}")
            with col2:
                st.metric("标准差", f"{np.std(data):.4f}")
                st.metric("方差", f"{np.var(data):.4f}")
            with col3:
                st.metric("最小值", f"{np.min(data):.4f}")
                st.metric("最大值", f"{np.max(data):.4f}")
            with col4:
                from scipy.stats import skew, kurtosis
                st.metric("偏度", f"{skew(data):.4f}")
                st.metric("峰度", f"{kurtosis(data):.4f}")

            fig = Visualizer.plot_histogram(data, bins=50, config=PlotConfig(title=f"{selected_var} 直方图"))
            st.plotly_chart(fig, use_container_width=True)


def math_calculation_tab():
    """数学计算标签页"""
    st.markdown('<div class="main-header">🔢 数学计算</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "表达式解析", "线性代数", "数值积分", "数值优化", "插值拟合"
    ])

    with tab1:
        st.markdown('<div class="sub-header">表达式解析与求值</div>', unsafe_allow_html=True)

        parser = ExpressionParser()
        expression = st.text_input("输入数学表达式", value="sin(x) + cos(y)")
        var_input = st.text_input("变量值（JSON格式）", value='{"x": 1.0, "y": 2.0}')

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("求值", use_container_width=True):
                try:
                    import json
                    vars_dict = json.loads(var_input)
                    result = parser.evaluate(expression, vars_dict)
                    st.success(f"结果: {result}")
                except Exception as e:
                    st.error(f"错误: {e}")
        with col2:
            diff_var = st.text_input("求导变量", value="x", key="diff_var")
            if st.button("求导", use_container_width=True):
                try:
                    result = parser.differentiate(expression, diff_var)
                    st.success(f"导数: {result}")
                except Exception as e:
                    st.error(f"错误: {e}")
        with col3:
            if st.button("简化", use_container_width=True):
                try:
                    result = parser.simplify(expression)
                    st.success(f"简化结果: {result}")
                except Exception as e:
                    st.error(f"错误: {e}")

    with tab2:
        st.markdown('<div class="sub-header">线性代数运算</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.write("矩阵 A")
            a_rows = st.number_input("A 的行数", value=3, min_value=1, key="a_rows")
            a_cols = st.number_input("A 的列数", value=3, min_value=1, key="a_cols")
            a_data = st.text_area("A 的数据（逗号分隔）", value="1,2,3,4,5,6,7,8,9", key="a_data")
        with col2:
            st.write("矩阵 B")
            b_rows = st.number_input("B 的行数", value=3, min_value=1, key="b_rows")
            b_cols = st.number_input("B 的列数", value=3, min_value=1, key="b_cols")
            b_data = st.text_area("B 的数据（逗号分隔）", value="9,8,7,6,5,4,3,2,1", key="b_data")

        operation = st.selectbox(
            "选择运算",
            ["矩阵乘法", "矩阵加法", "矩阵减法", "逆矩阵", "行列式", "特征值", "特征向量", "SVD分解", "LU分解", "QR分解"]
        )

        if st.button("执行运算", use_container_width=True):
            try:
                A = np.array([float(x) for x in a_data.split(',')]).reshape(int(a_rows), int(a_cols))
                B = np.array([float(x) for x in b_data.split(',')]).reshape(int(b_rows), int(b_cols))

                la = LinearAlgebra()

                if operation == "矩阵乘法":
                    result = la.matrix_multiply(A, B)
                    st.write("结果:", result)
                elif operation == "矩阵加法":
                    result = la.matrix_add(A, B)
                    st.write("结果:", result)
                elif operation == "矩阵减法":
                    result = la.matrix_subtract(A, B)
                    st.write("结果:", result)
                elif operation == "逆矩阵":
                    result = la.inverse(A)
                    st.write("逆矩阵:", result)
                elif operation == "行列式":
                    result = la.determinant(A)
                    st.write(f"行列式: {result}")
                elif operation == "特征值":
                    result = la.eigenvalues(A)
                    st.write("特征值:", result)
                elif operation == "特征向量":
                    eigvals, eigvecs = la.eigenvectors(A)
                    st.write("特征值:", eigvals)
                    st.write("特征向量:", eigvecs)
                elif operation == "SVD分解":
                    U, S, Vh = la.svd(A)
                    st.write("U:", U)
                    st.write("S:", S)
                    st.write("Vh:", Vh)
                elif operation == "LU分解":
                    P, L, U = la.lu_decomposition(A)
                    st.write("P:", P)
                    st.write("L:", L)
                    st.write("U:", U)
                elif operation == "QR分解":
                    Q, R = la.qr_decomposition(A)
                    st.write("Q:", Q)
                    st.write("R:", R)

            except Exception as e:
                st.error(f"错误: {e}")

    with tab3:
        st.markdown('<div class="sub-header">数值积分</div>', unsafe_allow_html=True)

        func_expr = st.text_input("被积函数 f(x)", value="sin(x)")
        col1, col2, col3 = st.columns(3)
        with col1:
            a = st.number_input("积分下限", value=0.0)
        with col2:
            b = st.number_input("积分上限", value=np.pi)
        with col3:
            method = st.selectbox("方法", ["quad", "trapz", "simpson", "gauss"])

        if st.button("计算积分", use_container_width=True):
            try:
                parser = ExpressionParser()

                def f(x):
                    return parser.evaluate(func_expr, {'x': x})

                result = integrate(f, a, b, method=method)
                st.success(f"积分结果: {result}")
            except Exception as e:
                st.error(f"错误: {e}")

    with tab4:
        st.markdown('<div class="sub-header">数值优化</div>', unsafe_allow_html=True)

        func_expr = st.text_input("目标函数 f(x)", value="(x[0]-2)**2 + (x[1]-3)**2", key="opt_func")
        x0_input = st.text_input("初始点", value="[1.0, 1.0]")
        method = st.selectbox("优化方法", ["lbfgs", "nelder_mead", "gradient_descent", "cg"])

        if st.button("最小化", use_container_width=True):
            try:
                parser = ExpressionParser()
                import ast
                x0 = np.array(ast.literal_eval(x0_input))

                def f(x):
                    return parser.evaluate(func_expr, {'x': x})

                x_min, f_min, info = minimize(f, x0, method=method)
                st.success(f"最小值: {f_min:.6f}")
                st.write(f"最优解: {x_min}")
                st.write(f"迭代次数: {info['n_iter']}")
                st.write(f"收敛: {info['converged']}")
            except Exception as e:
                st.error(f"错误: {e}")

    with tab5:
        st.markdown('<div class="sub-header">插值与拟合</div>', unsafe_allow_html=True)

        x_data = st.text_input("x 数据（逗号分隔）", value="0,1,2,3,4,5")
        y_data = st.text_input("y 数据（逗号分隔）", value="0,1,4,9,16,25")

        col1, col2 = st.columns(2)
        with col1:
            method = st.selectbox("插值方法", ["linear", "spline", "nearest", "akima", "pchip"])
        with col2:
            x_eval = st.number_input("插值点", value=2.5)

        if st.button("插值", use_container_width=True):
            try:
                x = np.array([float(v) for v in x_data.split(',')])
                y = np.array([float(v) for v in y_data.split(',')])

                interp = interpolate(x, y, method=method)
                result = interp(x_eval)
                st.success(f"f({x_eval}) = {result}")

                fig = Visualizer.plot_scatter(x, y, config=PlotConfig(title="原始数据与插值"))
                x_fine = np.linspace(x.min(), x.max(), 200)
                y_fine = interp(x_fine)
                fig.add_scatter(x=x_fine, y=y_fine, mode='lines', name='插值曲线', line=dict(color='red'))
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"错误: {e}")


def parameter_sweep_tab():
    """参数扫描标签页"""
    st.markdown('<div class="main-header">📈 参数扫描</div>', unsafe_allow_html=True)

    if not st.session_state.current_model:
        st.warning("⚠️ 请先在「模型定义」页面加载或创建模型")
        return

    model = st.session_state.current_model

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<div class="sub-header">扫描配置</div>', unsafe_allow_html=True)

        if not model.parameters:
            st.info("模型没有定义参数，无法进行参数扫描")
        else:
            param_name = st.selectbox("选择参数", list(model.parameters.keys()), key="sweep_param")

            col1a, col1b, col1c = st.columns(3)
            with col1a:
                start = st.number_input("起始值", value=0.5, key="sweep_start")
            with col1b:
                end = st.number_input("结束值", value=5.0, key="sweep_end")
            with col1c:
                n_points = st.number_input("点数", value=5, min_value=2, step=1, key="sweep_points")

            st.markdown("**仿真配置**")
            t_start = st.number_input("起始时间", value=0.0, step=1.0, key="sweep_t0")
            t_end = st.number_input("结束时间", value=20.0, step=1.0, key="sweep_tend")
            dt = st.number_input("时间步长", value=0.01, step=0.001, key="sweep_dt", format="%.4f")
            solver = st.selectbox("求解器", ["rk45", "rk4", "euler"], key="sweep_solver")

            if st.button("🚀 开始参数扫描", use_container_width=True):
                param_values = np.linspace(start, end, int(n_points))
                sweep = ParameterSweep(model)

                sim_config = SimulationConfig(
                    t_start=t_start,
                    t_end=t_end,
                    dt=dt,
                    solver_method=solver
                )

                progress_bar = st.progress(0)
                status_text = st.empty()

                def progress_cb(current, total):
                    progress_bar.progress(int(current / total * 100))
                    status_text.text(f"扫描进度: {current}/{total}")

                with st.spinner("正在执行参数扫描..."):
                    results = sweep.run_sweep(param_name, param_values, sim_config, progress_cb)
                    st.session_state.sweep_results = results

                progress_bar.progress(100)
                st.success(f"✅ 参数扫描完成，共 {len(results)} 组")

    with col2:
        st.markdown('<div class="sub-header">扫描结果</div>', unsafe_allow_html=True)

        if 'sweep_results' in st.session_state and st.session_state.sweep_results:
            results = st.session_state.sweep_results

            var_options = results[0]['result'].variable_names if results else []
            selected_var = st.selectbox("选择显示变量", var_options, key="sweep_var")

            if selected_var and results:
                fig = Visualizer._create_empty_fig(PlotConfig(
                    title=f"参数扫描: {param_name} -> {selected_var}",
                    x_label="时间 t",
                    y_label=selected_var
                ))

                for res in results:
                    sim_result = res['result']
                    if sim_result.status == SimulationStatus.COMPLETED and selected_var in sim_result.variable_names:
                        idx = sim_result.variable_names.index(selected_var)
                        fig.add_scatter(
                            x=sim_result.t,
                            y=sim_result.y[:, idx],
                            mode='lines',
                            name=f"{param_name} = {res['value']:.3f}"
                        )

                st.plotly_chart(fig, use_container_width=True)

                with st.expander("查看详细结果"):
                    for i, res in enumerate(results):
                        st.write(f"**运行 {i+1}**: {param_name} = {res['value']:.3f}")
                        sim_result = res['result']
                        if sim_result.status == SimulationStatus.COMPLETED:
                            if selected_var in sim_result.variable_names:
                                idx = sim_result.variable_names.index(selected_var)
                                data = sim_result.y[:, idx]
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("最大值", f"{np.max(data):.4f}")
                                with col2:
                                    st.metric("最小值", f"{np.min(data):.4f}")
                                with col3:
                                    st.metric("终值", f"{data[-1]:.4f}")
                        else:
                            st.error(f"仿真失败: {sim_result.error_message}")
                        st.markdown("---")


def pde_simulation_tab():
    """PDE仿真标签页"""
    st.markdown('<div class="main-header">🌊 PDE 仿真</div>', unsafe_allow_html=True)

    if not st.session_state.current_model:
        st.warning("⚠️ 请先在「模型定义」页面加载或创建PDE模型")
        return

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<div class="sub-header">PDE配置</div>', unsafe_allow_html=True)

        equation_type = st.selectbox("方程类型", ["heat", "wave", "diffusion"], format_func=lambda x: {
            "heat": "热传导方程",
            "wave": "波动方程",
            "diffusion": "扩散方程"
        }[x])

        method = st.selectbox("数值方法", ["explicit", "implicit", "crank-nicolson"], format_func=lambda x: {
            "explicit": "显式",
            "implicit": "隐式",
            "crank-nicolson": "Crank-Nicolson"
        }[x])

        col1a, col1b = st.columns(2)
        with col1a:
            x_start = st.number_input("X 起始", value=0.0)
            nx = st.number_input("X 网格点数", value=100, min_value=10, step=1)
        with col1b:
            x_end = st.number_input("X 结束", value=1.0)
            nt = st.number_input("时间步数", value=200, min_value=10, step=1)

        t_end = st.number_input("结束时间", value=0.1, step=0.01)
        alpha = st.number_input("扩散系数 alpha", value=0.01, step=0.001, format="%.4f")

        if st.button("🚀 运行 PDE 仿真", use_container_width=True):
            with st.spinner("正在求解 PDE..."):
                pde_sim = PDESimulation(st.session_state.current_model)
                result = pde_sim.run(
                    x_range=(x_start, x_end),
                    t_range=(0, t_end),
                    nx=int(nx),
                    nt=int(nt),
                    equation_type=equation_type,
                    method=method,
                    alpha=alpha
                )
                st.session_state.pde_result = result

            if result.get('status') == SimulationStatus.COMPLETED:
                st.success("✅ PDE 仿真完成")
            else:
                st.error(f"❌ 仿真失败: {result.get('error', '未知错误')}")

    with col2:
        st.markdown('<div class="sub-header">PDE 结果</div>', unsafe_allow_html=True)

        if 'pde_result' in st.session_state and st.session_state.pde_result:
            result = st.session_state.pde_result

            if result.get('status') == SimulationStatus.COMPLETED:
                x_grid = result['x_grid']
                t_grid = result['t_grid']
                solution = result['solution']

                plot_type = st.selectbox("图表类型", ["等值线图", "热力图", "3D曲面图", "演化曲线"])

                if plot_type == "等值线图":
                    fig = Visualizer.plot_contour(
                        x_grid, t_grid, solution,
                        PlotConfig(title="解的等值线图", x_label="位置 x", y_label="时间 t")
                    )
                    st.plotly_chart(fig, use_container_width=True)

                elif plot_type == "热力图":
                    fig = Visualizer.plot_heatmap(
                        x_grid, t_grid, solution,
                        PlotConfig(title="解的热力图", x_label="位置 x", y_label="时间 t")
                    )
                    st.plotly_chart(fig, use_container_width=True)

                elif plot_type == "3D曲面图":
                    X, T = np.meshgrid(x_grid, t_grid)
                    fig = Visualizer.plot_surface(
                        X, T, solution,
                        PlotConfig(title="3D 曲面图", x_label="位置 x", y_label="时间 t", z_label="u(x,t)")
                    )
                    st.plotly_chart(fig, use_container_width=True)

                elif plot_type == "演化曲线":
                    n_times = st.slider("显示的时间层数", 2, 20, 10)
                    time_indices = np.linspace(0, len(t_grid) - 1, n_times, dtype=int)
                    fig = Visualizer.plot_pde_evolution(
                        x_grid, t_grid, solution,
                        time_indices=time_indices,
                        config=PlotConfig(title="不同时刻的解分布", x_label="位置 x", y_label="u(x,t)")
                    )
                    st.plotly_chart(fig, use_container_width=True)

                st.markdown("**数据导出**")
                csv_buffer = io.StringIO()
                df = pd.DataFrame(solution, columns=x_grid, index=t_grid)
                df.index.name = 't'
                df.to_csv(csv_buffer)
                st.download_button(
                    "📄 导出 CSV",
                    csv_buffer.getvalue(),
                    "pde_result.csv",
                    "text/csv",
                    use_container_width=True
                )


def help_tab():
    """帮助标签页"""
    st.markdown('<div class="main-header">📖 使用帮助</div>', unsafe_allow_html=True)

    with st.expander("🚀 快速开始", expanded=True):
        st.markdown("""
        ### 1. 创建项目
        - 在「项目管理」页面点击「创建项目」
        - 输入项目名称和描述

        ### 2. 定义模型
        - 在「模型定义」页面可以选择加载示例模型
        - 或者编写 Python 脚本定义自己的模型
        - 添加参数和初始条件

        ### 3. 执行仿真
        - 在「仿真执行」页面配置仿真参数
        - 选择求解器和时间范围
        - 点击「执行仿真」

        ### 4. 查看结果
        - 在「结果可视化」页面查看各种图表
        - 导出数据和图表
        """)

    with st.expander("📐 模型定义指南"):
        st.markdown("""
        ### 模型脚本结构

        ```python
        import numpy as np

        def model_func(t, y, params):
            # t: 时间
            # y: 状态变量数组
            # params: 参数字典

            # 解包状态变量
            x, y, z = y

            # 获取参数
            sigma = params.get('sigma', 10.0)
            rho = params.get('rho', 28.0)
            beta = params.get('beta', 8/3)

            # 计算导数
            dx = sigma * (y - x)
            dy = x * (rho - z) - y
            dz = x * y - beta * z

            # 返回导数数组，顺序与状态变量一致
            return np.array([dx, dy, dz])
        ```

        ### 注意事项
        - 函数名必须为 `model_func`
        - 参数顺序必须为 (t, y, params)
        - 返回值必须是 numpy 数组
        """)

    with st.expander("⚙️ 求解器说明"):
        st.markdown("""
        ### ODE 求解器

        **欧拉法 (Euler)**
        - 最简单的一阶方法
        - 精度低，稳定性差
        - 适合快速测试

        **四阶龙格-库塔 (RK4)**
        - 四阶精度，经典方法
        - 固定步长
        - 精度和稳定性平衡

        **自适应步长 (RK45)**
        - 自适应调整步长
        - 精度高，效率高
        - 推荐使用

        ### PDE 求解器

        **显式方法**
        - 简单，条件稳定
        - 需要满足 CFL 条件

        **隐式方法**
        - 无条件稳定
        - 每步需要求解线性方程组

        **Crank-Nicolson**
        - 二阶精度
        - 无条件稳定
        - 推荐使用
        """)

    with st.expander("🔧 数学计算工具"):
        st.markdown("""
        ### 表达式解析
        支持常见的数学函数：sin, cos, tan, exp, log, sqrt 等

        ### 线性代数
        - 基本运算：加减乘、逆、行列式、迹
        - 矩阵分解：LU, QR, SVD, Cholesky
        - 特征值和特征向量
        - 线性方程组求解

        ### 数值积分
        - 自适应求积 (quad)
        - 梯形法 (trapz)
        - Simpson 法 (simpson)
        - 高斯求积 (gauss)

        ### 数值优化
        - L-BFGS （拟牛顿法）
        - Nelder-Mead （无导数）
        - 梯度下降
        - 共轭梯度法

        ### 插值与拟合
        - 线性插值
        - 样条插值
        - 多项式拟合
        - 最小二乘拟合
        """)


def main():
    """主函数"""
    sidebar_navigation()

    if st.session_state.active_tab == "项目管理":
        project_management_tab()
    elif st.session_state.active_tab == "模型定义":
        model_definition_tab()
    elif st.session_state.active_tab == "仿真执行":
        simulation_tab()
    elif st.session_state.active_tab == "结果可视化":
        visualization_tab()
    elif st.session_state.active_tab == "数学计算":
        math_calculation_tab()
    elif st.session_state.active_tab == "参数扫描":
        parameter_sweep_tab()
    elif st.session_state.active_tab == "PDE 仿真":
        pde_simulation_tab()
    elif st.session_state.active_tab == "帮助":
        help_tab()


if __name__ == "__main__":
    main()
