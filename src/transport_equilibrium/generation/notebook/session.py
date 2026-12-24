"""Явный выбор назначения. Предпросмотр не создаёт каталогов."""

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from ...project import Project
from ...core.config import PathConfig, ProjectConfig, ROOT_NAMES
from ...core.context import ProjectContext
from ...core.paths import ProjectPaths
from ...core.identifiers import ObjectId, ObjectType as T
from ...storage.filesystem import free_space
from ..series.work import snapshot

CONFIG = Path("configs/project/default.json")
MARK = ".generation-demo.json"
PATHS = {k: k for k in ROOT_NAMES}
DEFAULT = {"schema_version": 1, "paths": PATHS}
DEMO_NAME = "Transport Equilibrium · демонстрация"


def _root():
    here = Path.cwd().resolve()
    for path in (here, *here.parents):
        if (path / CONFIG).is_file() and (path / "pyproject.toml").is_file():
            return path
    raise ValueError("Откройте JupyterLab из корня проекта либо передайте main_root.")


def _absolute(value):
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Требуется абсолютный путь без ..")
    return path


def _safe(path):
    if path.resolve() != path or path.is_symlink() or path.is_junction():
        raise ValueError(f"Недопустимая ссылка в демо: {path}")


def _demo(root):
    _safe(root)
    if not root.exists():
        paths = ProjectPaths.build(root, {k: root / k for k in PATHS}, {k: "demo" for k in PATHS})
        return Project(ProjectContext(ProjectConfig(1, PathConfig(**PATHS)), paths)), None
    local = root / CONFIG.with_name("local.json")
    for item in (
        root / MARK,
        root / CONFIG,
        local,
        root / "registry/project.sqlite",
        *(root / k for k in PATHS),
    ):
        _safe(item)
    if not (root / MARK).is_file() or local.exists() or not (root / CONFIG).is_file():
        raise ValueError("Чужой или неполный каталог демо. Выберите новый путь.")
    meta = json.loads((root / MARK).read_text(encoding="utf-8"))
    if (
        json.loads((root / CONFIG).read_text(encoding="utf-8")) != DEFAULT
        or not isinstance(meta, dict)
        or meta.get("type") != "generation-demo-v1"
    ):
        raise ValueError("Демо изменено. Проверьте конфигурацию и маркер.")
    project = Project.open(root)
    if project.registry.status().state != "current":
        raise ValueError("Реестр демо отсутствует или несовместим. Автоматического обновления нет.")
    info = project.registry.info()
    if meta.get("uuid") != str(info.project_id) or info.project_name != DEMO_NAME:
        raise ValueError("UUID или имя демо не совпадает с маркером.")
    return project, info.project_id


def _create(root):
    # Publish a complete new folder, never merge it into an existing directory.
    root.parent.mkdir(parents=True, exist_ok=True)
    _safe(root)
    with TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp) / "project"
        (stage / CONFIG).parent.mkdir(parents=True)
        (stage / CONFIG).write_text(json.dumps(DEFAULT), encoding="utf-8")
        uid = Project.open(stage).registry.initialize(project_name=DEMO_NAME).project_id
        (stage / MARK).write_text(
            json.dumps(dict(type="generation-demo-v1", uuid=str(uid))), encoding="utf-8"
        )
        if root.exists():
            raise FileExistsError(root)
        stage.rename(root)


@dataclass
class Session:
    mode: str
    root: Path
    project: Project
    _uid: UUID | None

    def _checked(self):
        if self.mode == "demo":
            project, uid = _demo(self.root)
        else:
            project = Project.open(self.root)
            uid = project.project_id if project.registry.status().state == "current" else None
        if project.context != self.project.context or uid != self._uid:
            raise ValueError("Проект изменился. Откройте сеанс заново.")
        return project

    @property
    def free_bytes(self):
        return free_space(self.project.context.paths.data_root)

    def describe(self):
        paths = self.project.context.paths
        print("Назначение:", "ДЕМОНСТРАЦИЯ" if self.mode == "demo" else "ОСНОВНОЙ ПРОЕКТ")
        print("Корень:", self.root, "\nДанные:", paths.data_root, "\nРеестр:", paths.registry_path)
        print("Состояние:", self.project.registry.status().state, "· UUID:", self._uid or "—")
        print(f"Свободно на диске данных: {self.free_bytes/2**30:.2f} ГиБ")

    def initialize(self):
        project = self._checked()
        state = project.registry.status().state
        if state == "current":
            return project.registry.info()
        if state != "absent":
            raise ValueError("Требуется проверка реестра. Миграции выполняются отдельно.")
        if self.mode == "demo":
            _create(self.root)
            self.project, self._uid = _demo(self.root)
        else:
            self._uid = project.registry.initialize(project_name=self.root.name).project_id
        return self.project.registry.info()

    def _api(self):
        if not self._uid:
            raise ValueError("Нет готового реестра. Проверьте назначение и ID.")
        return self._checked().generation

    def preview(self, recipe):
        return self._checked().generation.preview(recipe)

    def saved(self, run_id):
        rid = ObjectId.parse(str(run_id), expected_type=T.RUN)
        recipe, plan, _, _ = snapshot(self._api().project, rid)
        return recipe, plan

    def start(self, recipe, *, request_key):
        return self._api().start(recipe, request_key=request_key)

    def resume(self, run_id, *, max_jobs=None):
        return self._api().resume(run_id, max_jobs=max_jobs)

    def retry_failed(self, run_id, *, max_iterations):
        return self._api().retry_failed(run_id, max_iterations=max_iterations)

    def audit(self, run_id):
        return self._api().audit(run_id)

    def load_sample(self, sample_id):
        return self._api().load_sample(sample_id)

    def graph(self, gid):
        return replace(self._api(), _readonly=True).load_graph(gid)

    def network(self, nid):
        return replace(self._api(), _readonly=True).load_network(nid)

    def _matches(self, kind, key):
        cursor = None
        while True:
            page = self.project.registry.objects.find_by_hash(
                object_type=kind, content_hash=key, hash_protocol_version=1, content_version=1, cursor=cursor
            )
            for record in page.items:
                yield record.object_id
            cursor = page.next_cursor
            if not cursor:
                return

    def publish_graph(self, graph):
        api = self._api()
        gh = graph.graph_hash
        for gid in self._matches(T.GRAPH, gh):
            if self.graph(gid).graph_hash == gh:
                return gid
        return api.publish_graph(graph, request_key="series:graph:" + gh).object_id

    def publish_network(self, gid, profile):
        api = self._api()
        gh = self.graph(gid).graph_hash
        nh = profile.network_hash
        for nid in self._matches(T.NETWORK, nh):
            if str(self.network(nid).graph_id) == str(gid):
                return nid
        return api.publish_network(gid, profile, request_key=f"series:network:{gh}:{nh}").object_id


def open_session(*, mode="demo", main_root=None):
    if mode not in ("demo", "main"):
        raise ValueError("Допустимы только demo и main")
    override = os.environ.get("TRANSPORT_EQ_DEMO_ROOT")
    if mode == "demo":
        if override is not None:
            root = _absolute(override)
        else:
            base = _root() if main_root is None else _absolute(main_root)
            root = base / "cache/generation_demo"
        project, uid = _demo(root)
    else:
        root = _root() if main_root is None else _absolute(main_root)
        project = Project.open(root)
        uid = project.project_id if project.registry.status().state == "current" else None
    return Session(mode, root, project, uid)
