"""项目管理模块"""

from __future__ import annotations

import os
import shutil
import uuid
import json
import yaml
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import zipfile
import tempfile

from ..models import Model


@dataclass
class ProjectInfo:
    """项目信息"""
    id: str
    name: str
    description: str = ""
    created_at: str = ""
    updated_at: str = ""
    models: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'models': self.models,
            'tags': self.tags
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ProjectInfo':
        return cls(
            id=data.get('id', str(uuid.uuid4())),
            name=data.get('name', ''),
            description=data.get('description', ''),
            created_at=data.get('created_at', ''),
            updated_at=data.get('updated_at', ''),
            models=data.get('models', []),
            tags=data.get('tags', [])
        )


class ProjectManager:
    """项目管理器"""

    def __init__(self, base_dir: str = None):
        if base_dir is None:
            base_dir = os.path.join(os.path.expanduser('~'), '.calc_sim', 'projects')
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)

    def _get_project_dir(self, project_id: str) -> str:
        """获取项目目录路径"""
        return os.path.join(self.base_dir, project_id)

    def _get_models_dir(self, project_id: str) -> str:
        """获取模型目录路径"""
        return os.path.join(self._get_project_dir(project_id), 'models')

    def _get_project_info_path(self, project_id: str) -> str:
        """获取项目信息文件路径"""
        return os.path.join(self._get_project_dir(project_id), 'project.yaml')

    def create_project(self, name: str, description: str = "", tags: Optional[List[str]] = None) -> ProjectInfo:
        """创建新项目"""
        project_id = str(uuid.uuid4())
        now = datetime.now().isoformat()

        project_dir = self._get_project_dir(project_id)
        os.makedirs(project_dir, exist_ok=True)
        os.makedirs(self._get_models_dir(project_id), exist_ok=True)

        project_info = ProjectInfo(
            id=project_id,
            name=name,
            description=description,
            created_at=now,
            updated_at=now,
            tags=tags or []
        )

        self._save_project_info(project_info)
        return project_info

    def _save_project_info(self, project_info: ProjectInfo):
        """保存项目信息"""
        project_info.updated_at = datetime.now().isoformat()
        with open(self._get_project_info_path(project_info.id), 'w', encoding='utf-8') as f:
            yaml.dump(project_info.to_dict(), f, default_flow_style=False, allow_unicode=True)

    def get_project(self, project_id: str) -> Optional[ProjectInfo]:
        """获取项目信息"""
        info_path = self._get_project_info_path(project_id)
        if not os.path.exists(info_path):
            return None
        with open(info_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return ProjectInfo.from_dict(data)

    def list_projects(self) -> List[ProjectInfo]:
        """列出所有项目"""
        projects = []
        if not os.path.exists(self.base_dir):
            return projects
        for project_id in os.listdir(self.base_dir):
            project_dir = self._get_project_dir(project_id)
            if os.path.isdir(project_dir):
                project = self.get_project(project_id)
                if project:
                    projects.append(project)
        projects.sort(key=lambda p: p.updated_at, reverse=True)
        return projects

    def update_project(self, project_id: str, **kwargs) -> Optional[ProjectInfo]:
        """更新项目信息"""
        project = self.get_project(project_id)
        if not project:
            return None
        for key, value in kwargs.items():
            if hasattr(project, key):
                setattr(project, key, value)
        self._save_project_info(project)
        return project

    def delete_project(self, project_id: str) -> bool:
        """删除项目"""
        project_dir = self._get_project_dir(project_id)
        if os.path.exists(project_dir):
            shutil.rmtree(project_dir)
            return True
        return False

    def save_model(self, project_id: str, model: Model) -> bool:
        """保存模型到项目"""
        models_dir = self._get_models_dir(project_id)
        os.makedirs(models_dir, exist_ok=True)

        model_path = os.path.join(models_dir, f"{model.metadata.name}.yaml")
        model.save_yaml(model_path)

        project = self.get_project(project_id)
        if project and model.metadata.name not in project.models:
            project.models.append(model.metadata.name)
            self._save_project_info(project)

        return True

    def load_model(self, project_id: str, model_name: str) -> Optional[Model]:
        """从项目加载模型"""
        model_path = os.path.join(self._get_models_dir(project_id), f"{model_name}.yaml")
        if not os.path.exists(model_path):
            return None
        return Model.load_yaml(model_path)

    def list_models(self, project_id: str) -> List[str]:
        """列出项目中的所有模型"""
        models_dir = self._get_models_dir(project_id)
        if not os.path.exists(models_dir):
            return []
        models = []
        for f in os.listdir(models_dir):
            if f.endswith('.yaml'):
                models.append(f[:-5])
        return models

    def delete_model(self, project_id: str, model_name: str) -> bool:
        """删除模型"""
        model_path = os.path.join(self._get_models_dir(project_id), f"{model_name}.yaml")
        if os.path.exists(model_path):
            os.remove(model_path)
            project = self.get_project(project_id)
            if project and model_name in project.models:
                project.models.remove(model_name)
                self._save_project_info(project)
            return True
        return False

    def export_project(self, project_id: str, export_path: str) -> bool:
        """导出项目为ZIP包"""
        project_dir = self._get_project_dir(project_id)
        if not os.path.exists(project_dir):
            return False

        with zipfile.ZipFile(export_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(project_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, project_dir)
                    zipf.write(file_path, arcname)

        return True

    def import_project(self, import_path: str) -> Optional[ProjectInfo]:
        """从ZIP包导入项目"""
        if not os.path.exists(import_path):
            return None

        project_id = str(uuid.uuid4())
        project_dir = self._get_project_dir(project_id)
        os.makedirs(project_dir, exist_ok=True)

        try:
            with zipfile.ZipFile(import_path, 'r') as zipf:
                zipf.extractall(project_dir)

            info_path = self._get_project_info_path(project_id)
            if os.path.exists(info_path):
                with open(info_path, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                data['id'] = project_id
                data['created_at'] = datetime.now().isoformat()
                data['updated_at'] = datetime.now().isoformat()
                project_info = ProjectInfo.from_dict(data)
                self._save_project_info(project_info)
                return project_info
            else:
                project_info = ProjectInfo(
                    id=project_id,
                    name=os.path.splitext(os.path.basename(import_path))[0],
                    created_at=datetime.now().isoformat(),
                    updated_at=datetime.now().isoformat()
                )
                self._save_project_info(project_info)
                return project_info

        except Exception as e:
            shutil.rmtree(project_dir, ignore_errors=True)
            raise e

    def duplicate_project(self, project_id: str, new_name: str) -> Optional[ProjectInfo]:
        """复制项目"""
        project = self.get_project(project_id)
        if not project:
            return None

        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            self.export_project(project_id, tmp_path)
            new_project = self.import_project(tmp_path)
            if new_project:
                new_project.name = new_name
                self._save_project_info(new_project)
            return new_project
        finally:
            os.unlink(tmp_path)
