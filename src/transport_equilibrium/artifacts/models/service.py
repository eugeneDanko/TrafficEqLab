"""Project-bound model operations. No implicit fit, evaluation or test permission."""

from dataclasses import dataclass

from . import loading, publication


@dataclass(frozen=True, slots=True)
class ModelService:
    project: object

    def publish(self, result):
        return publication.publish(self.project, result)

    def recover(self, training_id):
        return publication.recover(self.project, training_id)

    def load(self, model_id):
        return loading.checked(self.project, model_id)[0]

    def info(self, model_id):
        return loading.checked(self.project, model_id)[1]
