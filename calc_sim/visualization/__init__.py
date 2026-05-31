"""结果可视化模块"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass
import io
import base64

from ..simulation import SimulationResult


@dataclass
class PlotConfig:
    """图表配置"""
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    z_label: str = ""
    width: int = 800
    height: int = 600
    show_grid: bool = True
    show_legend: bool = True
    theme: str = "plotly_white"


class Visualizer:
    """可视化类"""

    @staticmethod
    def _create_empty_fig(config: PlotConfig) -> go.Figure:
        """创建空图表"""
        fig = go.Figure()
        fig.update_layout(
            title=config.title,
            xaxis_title=config.x_label,
            yaxis_title=config.y_label,
            width=config.width,
            height=config.height,
            showlegend=config.show_legend,
            template=config.theme,
            xaxis=dict(showgrid=config.show_grid),
            yaxis=dict(showgrid=config.show_grid)
        )
        return fig

    @staticmethod
    def plot_time_series(
        result: SimulationResult,
        variables: Optional[List[str]] = None,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """时间序列图"""
        if config is None:
            config = PlotConfig(title="时间序列", x_label="时间 t", y_label="值")

        if variables is None:
            variables = result.variable_names

        fig = Visualizer._create_empty_fig(config)

        for var_name in variables:
            if var_name in result.variable_names:
                idx = result.variable_names.index(var_name)
                fig.add_trace(go.Scatter(
                    x=result.t,
                    y=result.y[:, idx],
                    mode='lines',
                    name=var_name,
                    line=dict(width=2)
                ))

        return fig

    @staticmethod
    def plot_phase_space(
        result: SimulationResult,
        x_var: str,
        y_var: str,
        z_var: Optional[str] = None,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """相空间图"""
        if x_var not in result.variable_names or y_var not in result.variable_names:
            raise ValueError("变量不存在")

        x_idx = result.variable_names.index(x_var)
        y_idx = result.variable_names.index(y_var)

        if config is None:
            config = PlotConfig(
                title=f"相空间: {x_var} vs {y_var}",
                x_label=x_var,
                y_label=y_var
            )

        if z_var is not None and z_var in result.variable_names:
            z_idx = result.variable_names.index(z_var)
            fig = go.Figure(data=[go.Scatter3d(
                x=result.y[:, x_idx],
                y=result.y[:, y_idx],
                z=result.y[:, z_idx],
                mode='lines',
                line=dict(width=2),
                name='轨迹'
            )])
            config.z_label = z_var
        else:
            fig = go.Figure(data=[go.Scatter(
                x=result.y[:, x_idx],
                y=result.y[:, y_idx],
                mode='lines',
                line=dict(width=2),
                name='轨迹'
            )])

        fig.update_layout(
            title=config.title,
            xaxis_title=config.x_label,
            yaxis_title=config.y_label,
            width=config.width,
            height=config.height,
            template=config.theme
        )

        if z_var is not None:
            fig.update_layout(scene=dict(zaxis_title=config.z_label))

        return fig

    @staticmethod
    def plot_contour(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """2D等值线图"""
        if config is None:
            config = PlotConfig(title="等值线图", x_label="X", y_label="Y")

        fig = go.Figure(data=[go.Contour(
            x=x,
            y=y,
            z=z,
            contours=dict(
                showlabels=True,
                labelfont=dict(size=12, color='white')
            ),
            colorscale='Viridis'
        )])

        fig.update_layout(
            title=config.title,
            xaxis_title=config.x_label,
            yaxis_title=config.y_label,
            width=config.width,
            height=config.height,
            template=config.theme
        )

        return fig

    @staticmethod
    def plot_heatmap(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """2D热力图"""
        if config is None:
            config = PlotConfig(title="热力图", x_label="X", y_label="Y")

        fig = go.Figure(data=[go.Heatmap(
            x=x,
            y=y,
            z=z,
            colorscale='Viridis'
        )])

        fig.update_layout(
            title=config.title,
            xaxis_title=config.x_label,
            yaxis_title=config.y_label,
            width=config.width,
            height=config.height,
            template=config.theme
        )

        return fig

    @staticmethod
    def plot_surface(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """3D曲面图"""
        if config is None:
            config = PlotConfig(title="3D曲面图", x_label="X", y_label="Y", z_label="Z")

        fig = go.Figure(data=[go.Surface(
            x=x,
            y=y,
            z=z,
            colorscale='Viridis'
        )])

        fig.update_layout(
            title=config.title,
            width=config.width,
            height=config.height,
            template=config.theme,
            scene=dict(
                xaxis_title=config.x_label,
                yaxis_title=config.y_label,
                zaxis_title=config.z_label
            )
        )

        return fig

    @staticmethod
    def plot_pde_evolution(
        x_grid: np.ndarray,
        t_grid: np.ndarray,
        solution: np.ndarray,
        time_indices: Optional[List[int]] = None,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """PDE解的演化图"""
        if config is None:
            config = PlotConfig(title="解的演化", x_label="位置 x", y_label="u(x,t)")

        fig = Visualizer._create_empty_fig(config)

        if time_indices is None:
            n_times = min(10, len(t_grid))
            time_indices = np.linspace(0, len(t_grid) - 1, n_times, dtype=int)

        for idx in time_indices:
            t = t_grid[idx]
            fig.add_trace(go.Scatter(
                x=x_grid,
                y=solution[idx, :],
                mode='lines',
                name=f't={t:.2f}',
                line=dict(width=2)
            ))

        return fig

    @staticmethod
    def plot_histogram(
        data: np.ndarray,
        bins: int = 30,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """直方图"""
        if config is None:
            config = PlotConfig(title="直方图", x_label="值", y_label="频数")

        fig = go.Figure(data=[go.Histogram(
            x=data,
            nbinsx=bins,
            marker=dict(color='rgba(0, 100, 255, 0.7)')
        )])

        fig.update_layout(
            title=config.title,
            xaxis_title=config.x_label,
            yaxis_title=config.y_label,
            width=config.width,
            height=config.height,
            template=config.theme
        )

        return fig

    @staticmethod
    def plot_scatter(
        x: np.ndarray,
        y: np.ndarray,
        labels: Optional[List[str]] = None,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """散点图"""
        if config is None:
            config = PlotConfig(title="散点图", x_label="X", y_label="Y")

        fig = go.Figure(data=[go.Scatter(
            x=x,
            y=y,
            mode='markers',
            text=labels,
            marker=dict(
                size=8,
                color='rgba(0, 100, 255, 0.7)',
                line=dict(width=1, color='DarkSlateGrey')
            )
        )])

        fig.update_layout(
            title=config.title,
            xaxis_title=config.x_label,
            yaxis_title=config.y_label,
            width=config.width,
            height=config.height,
            template=config.theme
        )

        return fig

    @staticmethod
    def plot_bar(
        categories: List[str],
        values: np.ndarray,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """柱状图"""
        if config is None:
            config = PlotConfig(title="柱状图", y_label="值")

        fig = go.Figure(data=[go.Bar(
            x=categories,
            y=values,
            marker=dict(color='rgba(0, 100, 255, 0.7)')
        )])

        fig.update_layout(
            title=config.title,
            yaxis_title=config.y_label,
            width=config.width,
            height=config.height,
            template=config.theme
        )

        return fig

    @staticmethod
    def plot_multi(
        plots: List[go.Figure],
        rows: int,
        cols: int,
        subplot_titles: Optional[List[str]] = None,
        config: Optional[PlotConfig] = None
    ) -> go.Figure:
        """多子图"""
        if config is None:
            config = PlotConfig()

        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=subplot_titles
        )

        for i, plot_fig in enumerate(plots):
            row = (i // cols) + 1
            col = (i % cols) + 1
            for trace in plot_fig.data:
                fig.add_trace(trace, row=row, col=col)

        fig.update_layout(
            width=config.width * cols,
            height=config.height * rows,
            title=config.title,
            template=config.theme,
            showlegend=config.show_legend
        )

        return fig

    @staticmethod
    def export_figure(fig: go.Figure, format: str = 'html') -> Union[str, bytes]:
        """导出图表"""
        format = format.lower()
        if format == 'html':
            return fig.to_html(include_plotlyjs='cdn')
        elif format == 'png':
            return fig.to_image(format='png')
        elif format == 'svg':
            return fig.to_image(format='svg')
        elif format == 'pdf':
            return fig.to_image(format='pdf')
        elif format == 'json':
            return fig.to_json()
        else:
            raise ValueError(f"不支持的导出格式: {format}")

    @staticmethod
    def figure_to_base64(fig: go.Figure, format: str = 'png') -> str:
        """将图表转换为base64字符串"""
        img_bytes = fig.to_image(format=format)
        return base64.b64encode(img_bytes).decode('utf-8')


class DataExporter:
    """数据导出类"""

    @staticmethod
    def to_csv(result: SimulationResult, filepath: str):
        """导出为CSV"""
        import pandas as pd
        data = {'t': result.t}
        for i, name in enumerate(result.variable_names):
            data[name] = result.y[:, i]
        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)

    @staticmethod
    def to_numpy(result: SimulationResult, filepath: str):
        """导出为NumPy格式"""
        data = {
            't': result.t,
            'y': result.y,
            'variable_names': result.variable_names
        }
        np.savez(filepath, **data)

    @staticmethod
    def to_json(result: SimulationResult, filepath: str):
        """导出为JSON"""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

    @staticmethod
    def pde_to_csv(
        x_grid: np.ndarray,
        t_grid: np.ndarray,
        solution: np.ndarray,
        filepath: str
    ):
        """导出PDE结果为CSV"""
        import pandas as pd
        df = pd.DataFrame(solution, columns=x_grid, index=t_grid)
        df.index.name = 't'
        df.to_csv(filepath)
