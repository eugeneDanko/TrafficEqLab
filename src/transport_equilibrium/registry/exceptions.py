"""Диагностика операций SQLite с сохранением фазы и кода ошибки."""

import sqlite3

from ..core.exceptions import ProjectError


class RegistryError(ProjectError):
    def __init__(self, phase: str, message: str, *, code: int | None = None):
        self.path = None
        self.version = None
        self.applied_versions = ()
        self.phase = phase
        self.sqlite_errorcode = code
        super().__init__(f"{phase}: {message}")


class RegistryOpenError(RegistryError):
    """Путь, режим доступа или открытие файла."""


class RegistryConfigurationError(RegistryError):
    """Недопустимые параметры соединения."""


class RegistryBusyError(RegistryError):
    """SQLite не смог получить блокировку."""


class RegistryTransactionError(RegistryError):
    """Нарушение границ или ошибка управления транзакцией."""


class RegistryRollbackError(RegistryTransactionError):
    """Откат не удался, соединение выведено из использования."""


class RegistryNotInitializedError(RegistryError):
    """Файл реестра отсутствует."""


class RegistryConflictError(RegistryError):
    """Назначение занято или имя проекта не совпадает."""


class RegistryIntegrityError(RegistryError):
    """Нарушена структура, история или паспорт."""


class RegistryCompatibilityError(RegistryError):
    """Для доступа нужна другая версия схемы."""


class MigrationError(RegistryError):
    """Дефект ресурса или ошибка конкретного шага."""


class ReservationArgumentError(RegistryError):
    """Некорректный аргумент операции с резервом."""


class ReservationConflictError(RegistryConflictError):
    """Конфликт ключа запроса или конечного состояния."""


class ReservationNotFoundError(RegistryError):
    """Резерв с таким номером или ключом не найден."""


class ReservationExhaustedError(RegistryError):
    """Диапазон не помещается в оставшееся пространство номеров."""


class ObjectArgumentError(RegistryError):
    """Некорректные данные или фильтры каталога."""


class ObjectNotFoundError(RegistryError):
    """Идентификатор не зарегистрирован."""


class ObjectUnavailableError(RegistryError):
    """Запись существует, но недоступна для использования."""


class ObjectConflictError(RegistryConflictError):
    """Неизменяемые поля уже зарегистрированного объекта отличаются."""


class ObjectReservationError(RegistryError):
    """Резерв не подходит для регистрации набора."""


class ObjectStatusError(RegistryConflictError):
    """Недопустимый переход или устаревший статус."""


def is_busy(exc: sqlite3.Error) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    return code is not None and (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def sqlite_failure(phase: str, exc: sqlite3.Error, default: type[RegistryError]) -> RegistryError:
    error = RegistryBusyError if is_busy(exc) else default
    return error(phase, str(exc), code=getattr(exc, "sqlite_errorcode", None))
