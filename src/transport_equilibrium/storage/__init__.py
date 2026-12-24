"""Project-bound storage. No database or optional imports at startup."""

from dataclasses import dataclass

from ..core.paths import ProjectPaths
from . import filesystem, integrity, manifest, publication, recovery
from .filesystem import CorruptPackage, PublicationConflict, StorageError
from .formats import ArraySpec
from .manifest import FileSpec, Manifest
from .publication import Prepared, Publication, Stage
from .workspace import Workspace

__all__ = [
    "Storage", "Workspace", "ArraySpec", "FileSpec", "Manifest", "Stage", "Prepared",
    "Publication", "StorageError", "CorruptPackage", "PublicationConflict",
]


@dataclass(frozen=True, slots=True)
class Storage:
    paths: ProjectPaths

    def resolve(self, root, address):
        return filesystem.resolve(self.paths, root, address)

    def workspace(self, process, run_id, *, stage=None) -> Workspace:
        area = Workspace(self.paths, process, run_id, stage)
        self.resolve("data", area.relative)
        return area

    def free_space(self, root, address) -> int:
        return filesystem.free_space(self.resolve(root, address))

    def check_writable(self, root, address) -> bool:
        return filesystem.check_writable(self.paths, root, address)

    def prepare(self, root, directory, object_id, *, schema_version=1, block_number=None) -> Stage:
        return publication.prepare(self.paths, root, directory, object_id, schema_version=schema_version,
                                   block_number=block_number)

    def publish(self, item: Prepared, *, resume=False) -> Publication:
        return publication.publish(self.paths, item, resume=resume)

    def read_manifest(self, root, address, *, expected_sha256) -> Manifest:
        return manifest.read_manifest(self.paths, root, address, expected_sha256=expected_sha256)

    def verify(self, root, address, *, expected_sha256, mode="full") -> integrity.Report:
        return integrity.verify(self.paths, root, address, expected_sha256=expected_sha256, mode=mode)

    def inspect_publication(self, root, address, *, expected_sha256) -> recovery.Inspection:
        return recovery.inspect_publication(self.paths, root, address, expected_sha256=expected_sha256)

    def pending(self, root, directory) -> tuple[str, ...]:
        return recovery.pending(self.paths, root, directory)
