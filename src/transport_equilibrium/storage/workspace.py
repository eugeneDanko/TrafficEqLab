"""Explicit work area for one run."""

from dataclasses import dataclass

from ..core.paths import ProjectPaths
from .filesystem import address, atomic_write, ensure_directory, resolve
from .formats.json import encode, read_json


@dataclass(frozen=True, slots=True)
class Workspace:
    paths: ProjectPaths
    process: str
    run_id: str
    stage: str | None = None

    @property
    def relative(self) -> str:
        parts = [self.process, self.run_id]
        if self.stage is not None:
            parts.insert(1, self.stage)
        return "work/" + "/".join(address(p, component=True) for p in parts)

    @property
    def path(self):
        return resolve(self.paths, "data", self.relative)

    def save(self, name: str, value: dict) -> None:
        if name not in ("request", "plan", "state") or type(value) is not dict:
            raise ValueError("Expected request, plan or state and a JSON object")
        data = encode(value)
        ensure_directory(self.paths, "data", self.relative)
        atomic_write(self.paths, "data", f"{self.relative}/{name}.json", data, replace=name == "state")

    def load(self, name: str) -> dict:
        if name not in ("request", "plan", "state"):
            raise ValueError(name)
        return read_json(resolve(self.paths, "data", f"{self.relative}/{name}.json"), required=())
