class ProjectError(Exception):
    """Ошибка проекта."""


class ConfigurationError(ProjectError):
    """Ошибка чтения или структуры настроек."""


class ProjectPathError(ProjectError):
    """Недопустимый путь проекта."""


class IdentifierError(ProjectError):
    """Некорректный идентификатор объекта."""


class VersionError(ProjectError):
    """Некорректная версия компонента."""


class UnsupportedVersionError(VersionError):
    """Версия или протокол не поддерживается."""


class HashingError(ProjectError):
    """Ошибка вычисления хеша."""


class CanonicalizationError(HashingError):
    """Значение не имеет канонического представления."""


class FileHashError(HashingError):
    """Не удалось прочитать файл для вычисления хеша."""


class SeedError(ProjectError):
    """Недопустимый родительский seed или адрес операции."""
