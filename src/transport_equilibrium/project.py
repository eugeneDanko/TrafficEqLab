from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from .core.config import PathConfig, ProjectConfig, layers
from .core.context import ProjectContext
from .core.paths import ProjectPaths, project_directory, storage_directory
from .publication_service import PublicationService
from .registry import Registry
from .storage import Storage


@dataclass(frozen=True, slots=True)
class Project:
    context: ProjectContext

    @classmethod
    def open(cls, root: str | Path, *, overrides: dict | None = None) -> "Project":
        """Прочитать настройки и вычислить пути без инициализации хранилищ."""
        root = project_directory(root)
        values, roots, sources = {}, {}, {}
        for source, layer in layers(root, overrides):
            for name, value in layer.items():
                roots[name] = storage_directory(root, value, source, name)
                sources[name] = source
                values[name] = value

        config = ProjectConfig(schema_version=1, paths=PathConfig(**values))
        paths = ProjectPaths.build(root, roots, sources)
        return cls(ProjectContext(config, paths))

    @property
    def registry(self) -> Registry:
        return Registry(self.context.paths.registry_path)

    @property
    def project_id(self) -> UUID:
        return self.registry.info().project_id

    @property
    def storage(self) -> Storage:
        return Storage(self.context.paths)

    @property
    def publications(self) -> PublicationService:
        return PublicationService(self.context.paths)

    @property
    def generation(self):
        from .generation.service import GenerationService

        return GenerationService(self)

    @property
    def datasets(self):
        from .datasets.service import DatasetService

        return DatasetService(self)

    @property
    def experiments(self):
        from .artifacts.experiments.service import ExperimentService

        return ExperimentService(self)

    @property
    def evaluations(self):
        from .artifacts.evaluations.service import EvaluationService

        return EvaluationService(self)

    @property
    def models(self):
        from .artifacts.models.service import ModelService

        return ModelService(self)

    @property
    def schemes(self):
        from .artifacts.schemes.service import SchemeService

        return SchemeService(self)

    @property
    def splits(self):
        from .splitting.service import SplitService

        return SplitService(self)
