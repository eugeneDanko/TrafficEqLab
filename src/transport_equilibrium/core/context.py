from dataclasses import dataclass

from .config import ProjectConfig
from .paths import ProjectPaths


@dataclass(frozen=True, slots=True)
class ProjectContext:
    config: ProjectConfig
    paths: ProjectPaths
