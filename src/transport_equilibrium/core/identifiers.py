"""Типизированные адреса объектов внутри одного проекта."""

import re
from dataclasses import dataclass
from enum import Enum

from .exceptions import IdentifierError


class ObjectType(Enum):
    GRAPH = "G", 4
    BPR = "BPR", 4
    NETWORK = "NET", 4
    DEMAND = "DEM", 8
    DEMAND_PAIR = "PAIR", 6
    SAMPLE = "SMP", 8
    SAMPLE_BLOCK = "BLK", 6
    DATASET = "DS", 4
    SPLIT = "SPL", 4
    SCHEME = "SCH", 4
    MODEL = "MDL", 4
    EVALUATION = "EVL", 4
    TASK = "TASK", 3
    EXPERIMENT = "EXP", 3
    RUN = "RUN", 6
    SOLVER_JOB = "JOB", 8

    @property
    def prefix(self) -> str:
        return self.value[0]

    @property
    def width(self) -> int:
        return self.value[1]


_BY_PREFIX = {kind.prefix: kind for kind in ObjectType}


@dataclass(frozen=True, slots=True)
class ObjectId:
    object_type: ObjectType
    number: int

    def __post_init__(self):
        if not isinstance(self.object_type, ObjectType):
            raise IdentifierError("Тип идентификатора должен быть ObjectType")
        if type(self.number) is not int or not 1 <= self.number < 2**63:
            raise IdentifierError("Номер должен быть положительным целым в пределах int64")

    def __str__(self) -> str:
        return f"{self.object_type.prefix}-{self.number:0{self.object_type.width}d}"

    @classmethod
    def parse(cls, text: str, *, expected_type: ObjectType | None = None) -> "ObjectId":
        match = re.fullmatch(r"([A-Z]+)-([0-9]{1,19})", text) if type(text) is str else None
        if not match or match[1] not in _BY_PREFIX:
            raise IdentifierError(f"Недопустимый идентификатор {text!r}")
        result = cls(_BY_PREFIX[match[1]], int(match[2]))
        if str(result) != text:
            raise IdentifierError(f"Неканоническая запись {text!r}, ожидается {result}")
        if expected_type is not None and result.object_type is not expected_type:
            raise IdentifierError(f"Получен {text}, ожидался тип {expected_type!r}")
        return result
