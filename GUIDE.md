# TrafficEqLab · Подробное руководство

Начните с [установки и демонстрации](README.md). Здесь собраны технические примеры и материалы разработки за разные этапы проекта. Для примеров с Path.cwd() запускайте Python в корне репозитория. Два отдельных окружения в старых инструкциях необязательны.

**От SPL до оценки модели.** [03 · Обучение и экспорт](notebooks/03_models/03_training.ipynb) → [04 · Независимая оценка](notebooks/03_models/04_evaluation.ipynb) · [контракты и ограничения](docs/architecture/dataloading-models.md) · [метрики и отчёт](docs/specifications/model-evaluation.md). Оба ноутбука начинаются с отключёнными операциями и пустыми путями.

Для локального ядра **TES CPU (PyTorch)** выполните команды в PowerShell.

~~~powershell
# Откройте PowerShell в корне клонированного репозитория.
$env:JUPYTER_PATH = (Resolve-Path .venv-proto\share\jupyter).Path
$env:TEMP = $env:TMP = $env:TMPDIR = (Resolve-Path cache).Path
.\.venv\Scripts\python.exe -m jupyterlab notebooks\03_models
~~~

JupyterLab работает из .venv, модель выполняется в .venv-proto. При пересоздании окружения дополнительно установите в него ipykernel и зарегистрируйте ядро внутри .venv-proto с помощью `.\.venv-proto\Scripts\python.exe -I -B -m ipykernel install --prefix (Resolve-Path .venv-proto).Path --name tes-cpu --display-name 'TES CPU (PyTorch)'`. Установку пакета с PyTorch и зависимостями генерации см. ниже.

В 03 заполните `ROOT` и `SPL_ID`, выберите `ARCH`, проверьте совместимость. Для разного числа вершин подойдут `edge`, `mpnn` и `hetgat` с `HET_VARIANT = "C"`. Для обучения задайте `TRAIN = True` и новый каталог `EXPORT`. Передайте его путь и `MODEL_HASH` в 04, проверьте тот же SPL, включите `RUN`. Сначала используйте val. Запись отчёта требует имени нового файла `REPORT_PATH`. Для сохранения результатов в самом проекте доступны [публикация модели, оценки и постановки](#эксперименты-и-единый-каталог-исследований) и [проверка ссылок](docs/tasks/EXP-003.1.md). [Ноутбук 06](notebooks/04_experiments/06_persistent_experiment.ipynb) показывает сохранение EXP, повторное использование модели и продолжение из нового ядра. Для пробы достаточно задать `MODE = "demo"`.

[Дорожная карта и критерии перехода](docs/architecture/project-roadmap.md) · [GEN-005. Сводка характеристик графа](docs/tasks/GEN-005.md). Генератор MVP принят по [GEN-006](docs/tasks/GEN-006.md). [Контракт Sample](docs/specifications/generator-samples.md) описывает передачу образцов в datasets. DATA-001 и DATA-002 завершены.

**Проверка условий эксперимента.** В [примере для HetGAT-C](#experiment-design) можно перечислить варианты декодера и проверить их до обращения к данным. Доступны [ТЗ EXP-001.1](docs/tasks/EXP-001.1.md) и [контрольные конфигурации](docs/tasks/EXP-001.1.examples.json).

**Графовые модели и оценка.** [Edge, MPNN, HetGAT и KAN](docs/tasks/MODEL-003-004.md) используют общий путь обучения по SPL. [Оценка полного раздела](docs/tasks/MET-001-EVAL-001.md) проверяет происхождение входов, ошибку и физическую допустимость потока.

**Рабочая Flat MLP.** Доступны [обучение по опубликованному SPL и восстановление прогноза](docs/tasks/DATA-003-TRAIN-001.md). Сквозной пример ниже использует одноразовый проект.

**Технические прототипы.** [PROTO-001.1](docs/tasks/PROTO-001.1.md) проверяет один шаг Flat MLP на CPU. В [PROTO-001.2 и PROTO-001.3](docs/tasks/PROTO-001.2-3.md) проверены Edge/MPNN и HetGAT с заменяемым KAN-блоком. [Связь Models и DataLoading](docs/architecture/dataloading-models.md) · [восемь семейств и проверка OD](docs/architecture/model-families.md).

**Разделение выборок.** [Конструктор](notebooks/02_data_preparation/03_split_builder.ipynb) · [Аудит и публикация](notebooks/02_data_preparation/04_split_audit.ipynb) · [Архитектура DATA-002](docs/specifications/splitting.md) · [ТЗ DATA-002.1](docs/tasks/DATA-002.1.md). Первый этап охватывает спецификацию, неделимые группы и предварительную проверку ограничений. Доступен `project.splits.analyze(spec)` без назначения разделов. В [DATA-002.2.1](docs/tasks/DATA-002.2.1.md) реализованы внутренние операции с группами и точная оценка назначения. Доступны [поиск, предпросмотр и независимый аудит](docs/specifications/split-search.md) через `project.splits.preview(spec)` и `project.splits.audit(candidate)`.

**Архитектурный черновик 0.1 · 15 декабря 2026 года.** Согласована общая схема будущей системы. Имена файлов и методы API предварительные. Фактическое состояние работ отражено в [журнале проекта](PROGRESS_CREATED.md).

**Проектирование генератора.** [Единый паспорт характеристик графа TOP-001](docs/specifications/graph-passport.md) · [Задание TOP-001.1 на базовый расчёт](docs/tasks/TOP-001.1.md).

**Расширение паспорта.** [Паспорт standard TOP-001.2](docs/specifications/graph-passport-standard.md) · [TOP-001.2.1. Расстояния и близость](docs/tasks/TOP-001.2.1.md).

**Посредническая центральность.** [Спецификация TOP-001.2.2](docs/specifications/graph-centrality.md) · [Задание для Исполнителя_1](docs/tasks/TOP-001.2.2.md).

**Локальная кластеризация и короткие циклы.** [Спецификация TOP-001.2.3](docs/specifications/graph-clustering.md) · [Задание для Исполнителя_1](docs/tasks/TOP-001.2.3.md).

**Районы графа.** Доступны [исходные и пользовательские разбиения TOP-001.2.4.1](docs/tasks/TOP-001.2.4.1.md) для генерации межрайонного спроса. [Спецификация районов и сообществ](docs/specifications/graph-communities.md).

**Пример корня на компьютере разработчика** — `D:\Transport_Equilibrium_Solver`. Задания по подготовке корня и первому запуску — [INF-000](docs/tasks/INF-000.md) и [INF-001](docs/tasks/INF-001.md).

[Карта каталогов и 17 пакетов](docs/architecture/layout.md) · [Контракты core, storage и registry](docs/architecture/infrastructure.md)

## Первый запуск в PowerShell

Проверено на Windows с CPython 3.13.12. При первой установке убедитесь, что команда `python` запускает нужный интерпретатор и в корне ещё нет `.venv`.

```powershell
# Откройте PowerShell в корне клонированного репозитория.
Get-Location
python -c "import sys; print(sys.executable, sys.version)"
$env:PIP_CACHE_DIR = Join-Path (Get-Location).Path 'cache\pip'
python -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install -e ".[dev,notebook,generation]"
& $python -m pip check
& $python -I -c "import transport_equilibrium as te; print(te.__file__)"
& $python -m pytest -q
& $python -m ipykernel install --sys-prefix --name transport-equilibrium --display-name "Python (Transport Equilibrium)"
& $python -m jupyterlab
```

При повторном запуске из корня проекта выполните `.\.venv\Scripts\python.exe -m jupyterlab`. Откройте [обзорный ноутбук](notebooks/00_project_overview.ipynb), выберите ядро **Python (Transport Equilibrium)** и выполните все ячейки. Перезапустите ядро и повторите запуск. В обоих случаях должны отображаться интерпретатор из `.venv`, версия Python, версия пакета `0.1.0` и тот же файл `src/transport_equilibrium/__init__.py`, что и при проверке импорта в PowerShell.

## Открытие проекта из Python и JupyterLab

Передайте абсолютный путь к каталогу с [основной конфигурацией](configs/project/default.json). Этот пример работает и из вложенного ноутбука.

```python
from transport_equilibrium import Project

from pathlib import Path
root = Path.cwd().resolve()
project = Project.open(root)
paths = project.context.paths
print(paths.graphs_root)
print(paths.registry_path)
print(paths.resolve("artifacts", "models/MDL-0012/provenance.json"))

trial = Project.open(root, overrides={"paths": {"data": "trial/data"}})
print(trial.context.paths.work_root)
```

По умолчанию графы находятся в `data/graphs`, путь реестра — `registry/project.sqlite`. Для `trial` рабочий каталог вычисляется как `trial/data/work`. Открытие читает настройки и вычисляет пути без создания каталогов, подключения к БД или переноса файлов.

Значения в необязательном `configs/project/local.json` заменяют отдельные поля из `default.json`. Аргумент `overrides` имеет высший приоритет и действует только для этого вызова. Чтобы применить изменения к новому снимку настроек, снова вызовите `Project.open`. См. [формат настроек и правила путей](docs/specifications/project-opening.md).

## Идентификаторы и воспроизводимость

Пример для Python 3.13 из корня проекта. Номер объекта уже известен. Создание `ObjectId` не резервирует его в реестре.

```python
from transport_equilibrium.core.identifiers import ObjectId, ObjectType
from transport_equilibrium.core.versions import (
    require_algorithm, require_protocol, require_schema_version,
    validate_algorithm_version, validate_schema_version,
)
from transport_equilibrium.core.hashing import (
    canonical_bytes, computation_key, content_hash, file_sha256,
)
from transport_equilibrium.core.randomness import child_seed

graph = ObjectId(ObjectType.GRAPH, 1)
assert ObjectId.parse("G-0001", expected_type=ObjectType.GRAPH) == graph
require_schema_version("graph", validate_schema_version(1), {1})
require_algorithm("example", validate_algorithm_version("1.0.0"),
                  expected_name="example", expected_version="1.0.0")
require_protocol("canonical", 1)
require_protocol("seed", 1)

payload = {"b": "ёж", "a": [1, 1.0, True, None]}
print(canonical_bytes(payload).decode("utf-8"))
print(content_hash("example", payload))
print(computation_key("example", payload))
print(file_sha256("configs/project/default.json"))

seed = child_seed(42, ["generation", "demand", 500, "attempt", 0])
assert seed == 7133577211087694598
```

`file_sha256` читает байты файла. Для структурированных данных выбирайте `content_hash` для сравнения содержимого и `computation_key` для сравнения заданий. В примере входы одинаковые, а хеши различаются из-за назначения. В реальном задании включайте в ключ существенные параметры и версии алгоритмов.

Аргумент `protocol` задаёт версию кодирования. Аргумент `version` задаёт версию состава полей для хеша или версию правила для `child_seed`. Для технического повтора сохраните родительский seed, полный путь и версии. При новой попытке меняйте только индекс после `"attempt"` у выбранного кандидата. См. [контракт и эталоны v1](docs/specifications/identity-and-reproducibility.md).

## Реестр через Project

В [INF-004.5 и INF-004.6](docs/tasks/INF-004.5-6.md) `project.registry` использует путь из `project.context.paths.registry_path` с учётом переопределений. Получение сервиса не открывает SQLite. Каждая операция закрывает свои соединения при выходе.

Последняя ячейка [обзорного ноутбука](notebooks/00_project_overview.ipynb) выполняет этот пример. После запуска в чистом ядре проверьте переход от `absent` к `current`, версию 5, UUID и строку `Проверка True`. Временный каталог удаляется при выходе из блока.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from transport_equilibrium import Project

with TemporaryDirectory() as temp:
    root = Path(temp).resolve()
    config = root / "configs" / "project" / "default.json"
    config.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    settings = {"schema_version": 1, "paths": {name: name for name in names}}
    config.write_text(json.dumps(settings), encoding="utf-8")

    project = Project.open(root)
    registry = project.registry
    assert registry.path == root / "registry" / "project.sqlite"
    print("Временная база", registry.path)
    print("До инициализации", registry.status().state)
    info = registry.initialize(project_name="Демонстрация")
    print("После инициализации", registry.status().state)
    print("Версия схемы", info.schema_version)
    print("UUID", project.project_id)
    report = registry.check()
    print("Проверка", report.ok)
    assert report.ok, report.issues
```

- `registry.status()` показывает состояние и версию. Только `registry.initialize(project_name=...)` создаёт каталог и базу. Паспорт доступен через `registry.info()`, постоянный UUID через `project.project_id`.
- Для старой схемы сначала проверьте `registry.migrations.plan()`. Обновление запускает `registry.migrations.apply()`. Резервы и каталог доступны через `registry.ids` и `registry.objects`.
- `registry.check()` проверяет один снимок в режиме чтения. Отчёт содержит `ok`, `path`, `schema_version` и кортеж `issues`. У каждой проблемы есть код `code`, адрес `address` и описание `detail`. Проверка учитывает отменённые резервы, сверяет счётчики и покрытие зарегистрированных объектов. Исправления автоматически не вносятся. Отсутствие файла отражается в отчёте. Ошибки доступа и блокировки вызывают исключения.
- В [тесте восстановления](tests/integration/test_registry_check.py) SQLite Backup API копирует одноразовую БД в новый файл и восстанавливает её в отдельном проекте. Публичной команды для перезаписи базы нет.

## Соединения SQLite и транзакции

В [INF-004.1](docs/tasks/INF-004.1.md) доступны два контекстных менеджера. Они проверены на одноразовых файловых базах с CPython 3.13.12 и SQLite 3.50.4. Вызов `Project.open()` не подключается к SQLite.

- `transport_equilibrium.registry.database.connection(path, *, mode, timeout_seconds=30.0)` принимает абсолютный путь к локальному файлу. Режим `ro` открывает существующую базу для чтения, `rw` разрешает запись, `rwc` дополнительно разрешает создание файла в существующей папке. Контекст закрывает соединение при выходе.
- `transport_equilibrium.registry.transactions.write_transaction(connection)` начинает короткую транзакцию через `BEGIN IMMEDIATE`. Все действия выполняйте на переданном соединении. Контекст сам подтверждает изменения или откатывает их при ошибке. Вложение и ручное завершение запрещены. Если SQLite досрочно откатил транзакцию, выйдите из блока перед новой попыткой.

На каждом соединении включены внешние ключи. Для записи требуется режим журнала `DELETE` и устанавливается `synchronous=FULL`. При конфликте блокировок `RegistryBusyError.phase` указывает этап отказа. Автоматического повтора операции нет. Подробнее в [архитектуре реестра](docs/specifications/sqlite-registry.md).

## Паспорт проекта и миграции SQLite

[INF-004.2](docs/tasks/INF-004.2.md) поставляет миграцию `0001_initial_registry.sql`. Она создаёт две таблицы STRICT. Таблица `project_info` хранит один паспорт проекта с UUIDv4, именем, временем создания в UTC и исходной версией пакета. В `schema_migrations` записываются номер, имя, SHA-256 исходных байтов SQL и время применения каждого шага.

Пример создаёт одноразовую базу в системном временном каталоге. При выходе из блока каталог удаляется.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from transport_equilibrium.registry import (
    initialize, inspect_registry, read_project_info, plan_migrations, apply_migrations,
)

with TemporaryDirectory() as temp:
    path = Path(temp).resolve() / "example.sqlite"
    assert inspect_registry(path).state == "absent"
    info = initialize(path, project_name="Пример")
    assert read_project_info(path) == info
    assert inspect_registry(path).state == "current"
    print(info.project_id, info.schema_version)
    assert plan_migrations(path).pending == ()
    assert apply_migrations(path).applied == ()
```

Повторный `initialize` с тем же именем и актуальной схемой возвращает прежний паспорт. При конфликте имени или повреждении файла инициализация останавливается. Для проверки используйте `inspect_registry`, для просмотра ожидающих шагов — `plan_migrations`. Только явный вызов `apply_migrations` обновляет существующий реестр. Если шаг завершился ошибкой, он откатывается вместе с записью истории. Ранее подтверждённые шаги сохраняются.

Проверки проводились только на временных базах. Устойчивость к потере питания не проверялась.

## Резервирование идентификаторов

[INF-004.3](docs/tasks/INF-004.3.md) добавляет миграцию `0002_id_reservations.sql`. В схеме v2 таблица `id_counters` содержит по одному счётчику для каждого из 16 типов объектов. В `id_reservations` один диапазон занимает одну строку независимо от размера. Для перехода с v1 сначала проверьте `plan_migrations(path)`, затем явно вызовите `apply_migrations(path)`. Операции с ID требуют существующую актуальную базу.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry import (
    initialize, reserve, reserve_range, get_reservation,
    get_reservation_by_key, cancel_reservation, counters,
)

with TemporaryDirectory() as temp:
    path = Path(temp).resolve() / "ids.sqlite"
    initialize(path, project_name="Пример")
    graph = reserve(path, ObjectType.GRAPH, request_key="graph/a")
    assert str(graph.object_id) == "G-0001"

    kind = ObjectType.SAMPLE
    batch = reserve_range(path, kind, count=1000, request_key="batch/a")
    assert batch.count == 1000 and batch.object_id is None
    assert batch.object_id_at(999).number == 1000
    assert get_reservation(path, batch.reservation_id) == batch
    cancelled = cancel_reservation(path, batch.reservation_id)
    assert get_reservation_by_key(path, "batch/a") == cancelled
    assert reserve_range(path, kind, count=1000, request_key="batch/a") == cancelled
    next_batch = reserve_range(path, kind, count=2, request_key="batch/b")
    assert next_batch.first_number == 1001 and counters(path)[kind] == 1002
```

Сохраните `request_key` до отправки запроса. При потере ответа повторите запрос с тем же ключом, типом и размером. Ключ уникален в проекте и чувствителен к регистру. Для нового намерения используйте новый ключ. Повтор возвращает текущее состояние, в том числе `cancelled` или `committed`. Отмена охватывает весь диапазон. Отменённые номера не возвращаются в оборот.

`counters(path)` возвращает неизменяемый снимок. Индексы в `object_id_at` начинаются с нуля. Подтверждение резерва выполняется внутри транзакции регистрации.

## Общий каталог объектов

В [INF-004.4](docs/tasks/INF-004.4.md) миграция `0003_objects.sql` добавляет таблицу `objects` и три индекса. Каталог принимает G, NET, BLK, DS, SPL, SCH, MDL, EVL и EXP. Обновление существующей базы до v3 выполняют явно через `apply_migrations`. Операции каталога сами не создают и не обновляют реестр.

Пример регистрирует метаданные двух демонстрационных графов с одинаковым хешем во временной базе. Входные данные и время создания сохраняются для повтора.

```python
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from transport_equilibrium.core.hashing import content_hash
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry import (
    ObjectRegistration, initialize, reserve_range, register_many,
    get, exists, get_record, find, find_by_hash, set_status,
)

with TemporaryDirectory() as temp:
    path = Path(temp).resolve() / "catalog.sqlite"
    initialize(path, project_name="Пример")
    batch = reserve_range(path, ObjectType.GRAPH, count=2, request_key="demo/graphs")
    digest = content_hash("example", {"nodes": 3})
    created = datetime.now(UTC).replace(microsecond=0)
    items = [
        ObjectRegistration(batch.object_id_at(i), 1, digest, 1, 1, created)
        for i in range(batch.count)
    ]
    rows = register_many(path, batch.reservation_id, items)
    assert get(path, "G-0001") == rows[0]
    matches = find_by_hash(path, object_type=ObjectType.GRAPH, content_hash=digest,
                           hash_protocol_version=1, content_version=1)
    assert matches.items == rows
    set_status(path, "G-0001", expected_status="available",
               status="archived", reason="Завершён обзор")
    assert not exists(path, "G-0001")
    assert get_record(path, "G-0001").status == "archived"
    assert len(find(path, status=None).items) == 2
```

Для одного номера используйте `register(path, reservation_id, item)`. Для диапазона передавайте в `register_many` ровно по одной записи на каждый номер в любом порядке. Вставка и подтверждение резерва проходят в одной транзакции. При потере ответа повторите исходный запрос, включая прежнее время создания. Каталог вернёт записи по номеру с текущими статусами. При несовпадении исходных полей возникнет конфликт.

`get` различает отсутствующий и недоступный объект. В обоих случаях `exists` возвращает `False`. Для административного чтения служат `get_record` и `find(status=None)` с указанием пути. Из `available` можно перейти в `archived`, `missing` или `invalid` с непустой причиной. Возврат в `available` требует проверки содержимого вызывающей стороной и явного `verified=True`. Каталог работает только с метаданными и не проверяет файлы.

По умолчанию поиск возвращает до 100 доступных записей, максимум 1000. Фильтры `min_number` и `max_number` включают границы. Время регистрации отбирается от `registered_from` включительно до `registered_to` исключительно. Для продолжения передайте `cursor=page.next_cursor` с теми же фильтрами и проектом. На последней странице курсор равен `None`. Обход без повторов и пропусков гарантируется при неизменном наборе записей. Курсор проверяется на искажение и не служит средством авторизации.

## Проверка хранилища генератора

[INF-005](docs/tasks/INF-005.md) работает с логическими корнями `data` и `artifacts` из конфигурации проекта. Для числовых форматов нужна группа `storage`. В уже установленной проектной среде из корня выполните `.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --no-cache-dir "numpy>=2.1" "h5py>=3.12"`. Для новой установки добавьте `storage` в список групп первого запуска, например `.[dev,notebook,storage]`.

Запустите следующий пример целиком в Python или Jupyter. Он создаст одноразовый проект и выведет `G-0001 BLK-000042 [1.0, 2.0]`. Файлы удалятся вместе с временным каталогом. Это проверка форматов и размещения на Windows. Пример использует готовые крошечные массивы и демонстрационные ID, без солвера и SQLite.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from transport_equilibrium import Project
from transport_equilibrium.storage import ArraySpec, FileSpec
from transport_equilibrium.storage.formats import read_hdf5_row

with TemporaryDirectory() as temp:
    root = Path(temp).resolve()
    config = root / "configs/project/default.json"
    config.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    config.write_text(json.dumps({"schema_version": 1, "paths": {k: k for k in names}}), encoding="utf-8")
    store = Project.open(root).storage
    work = store.workspace("generation", "run_0001", stage="graphs")
    work.save("state", {"step": 1})
    assert work.load("state") == {"step": 1}
    graph = store.prepare("data", "graphs/G-0001", "G-0001")
    graph.write("metadata.json", {"nodes": 2})
    graph.write("topology.npz", {"edges": np.array([[0, 1], [1, 0]], dtype="int32")})
    ready = graph.build_manifest({
        "metadata.json": FileSpec("metadata", required=("nodes",)),
        "topology.npz": FileSpec("topology", arrays={"edges": ArraySpec("int32", (2, 2))}),
    })
    result = store.publish(ready)
    assert store.verify(result.root, result.address, expected_sha256=result.sha256).ok
    assert store.publish(ready).reused
    folder = "networks/NET-0001/samples"
    block = store.prepare("data", folder, "BLK-000042", block_number=1)
    specs = {"demand": ArraySpec("float64", (1, 2, 2)), "equilibrium_flow": ArraySpec("float64", (1, 2))}
    block.write("block_0001.h5", {"demand": np.array([[[0., 1.], [2., 0.]]]),
                                  "equilibrium_flow": np.array([[1., 2.]])})
    item = block.build_manifest({"block_0001.h5": FileSpec("samples", arrays=specs)})
    published = store.publish(item)
    path = store.resolve("data", folder + "/block_0001.h5")
    row = read_hdf5_row(path, 0, specs=specs)
    print(result.object_id, published.object_id, row["equilibrium_flow"].tolist())
```

### Правила записи и проверки

- Передавайте адреса с прямой косой чертой относительно логического корня. `store.free_space("data", "work")` возвращает байты, `store.check_writable("data", "work")` проверяет существующий каталог временной записью. Рабочая область создаётся при первом сохранении. Повтор `work.save("request", ...)` или `work.save("plan", ...)` допустим при том же содержимом. Обновление `state` заменяет файл после записи и синхронизации временного соседа.
- `stage.write` записывает только новые файлы. Поддерживаются JSON, CSV с заголовком, NPY, NPZ и HDF5. Укажите обязательные поля JSON, колонки CSV или атрибуты HDF5 в `required`. Для NPY используйте ключ `array` в `arrays`, для NPZ и HDF5 укажите имена массивов и точные dtype и форму. Для CSV передайте `header` при записи. Структурные проверки не оценивают транспортную модель.
- Адреса файлов в манифесте отсчитываются от его каталога. Версия 1 фиксирует логический корень, адрес самого манифеста, тип и ID объекта, версию схемы, отсортированные записи с ролью, размером, SHA-256 и требованиями к формату. Сохраните результат `build_manifest` вне комплекта до размещения. Доверенный SHA-256 манифеста берётся из этой записи. В `verify` режим `quick` проверяет сам манифест, наличие и размеры, а `full` по умолчанию сверяет также хеши и читает форматы. Перед первой регистрацией и при восстановлении нужен `full`.
- На Windows готовый каталог размещается переименованием на том же томе без замены назначения. Повтор сверяет имеющийся комплект. Конфликтующий или повреждённый комплект остаётся на месте. Для запроса и плана требуется поддержка жёстких ссылок. Проверки путей рассчитаны на штатные процессы проекта и не обеспечивают защиту от произвольной одновременной подмены файловой системы внутри системного вызова.
- У блока локальный номер в имени и глобальный BLK в манифесте. Манифест сети остаётся неизменным. В примере для краткости показан только каталог блока. В рабочем сценарии сначала публикуется сеть. Признак завершения блока — проверенный отдельный манифест. Если запись остановилась после размещения HDF5, `store.inspect_publication(item.root, item.address, expected_sha256=item.sha256)` покажет `incomplete`. Чтобы продолжить, восстановите тот же объект `Prepared(**saved)` из заранее сохранённого `dataclasses.asdict(item)` и вызовите `store.publish(item, resume=True)`. После сверки подготовленного манифеста и размещённых данных будет добавлен только манифест. `store.pending("data", folder)` перечисляет оставшиеся непустые области подготовки и временные файлы на этом уровне. Очистка и регистрация автоматически не выполняются.

## Публикация через Project

[INF-006 и INF-007](docs/tasks/INF-006-7.md) связывают файлы с реестром схемы v4. Для ранее созданной базы проверьте `project.registry.migrations.plan()` и явно примените `project.registry.migrations.apply()`. Миграция 0004 добавляет `publications` и `files`. Автономные записи старого каталога сохраняются. Для них нет подтверждённого адреса публикации.

Пример создаёт одноразовый проект и публикует JSON с метаданными. NumPy и h5py для него не нужны. В результате появится строка `G-0001 graphs/G-0001/files.manifest.json available`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from transport_equilibrium import Project
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.core.hashing import content_hash
from transport_equilibrium.publication_service import PublicationRequest
from transport_equilibrium.storage import FileSpec

with TemporaryDirectory() as temp:
    root = Path(temp).resolve()
    cfg = root / "configs/project/default.json"
    cfg.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    cfg.write_text(json.dumps({"schema_version": 1, "paths": {k: k for k in names}}), encoding="utf-8")
    project = Project.open(root)
    project.registry.initialize(project_name="trial")
    data = {"nodes": 2}
    request = PublicationRequest(project.project_id, "trial/graph", ObjectType.GRAPH, content_hash("graph", data))

    def write(stage):
        stage.write("metadata.json", data)
        return {"metadata.json": FileSpec("metadata", required=("nodes",))}

    result = project.publications.publish(request, writer=write)
    assert project.publications.recover(request.request_key).reused
    assert project.publications.get(result.object_id, verify="full").manifest_sha256 == result.manifest_sha256
    assert project.registry.check().ok
    print(result.object_id, result.address, result.status)
```

- `PublicationRequest` привязан к UUID проекта. Его `content_hash` задаёт предметный модуль по логическому содержимому. Координатор отдельно фиксирует SHA-256 манифеста и каждого файла. Повтор с тем же ключом и прежними входами сохраняет ID. Для нового содержимого нужен новый ключ. Блок требует `network_id` и локальный `block_number`, глобальный BLK выдаёт реестр.
- `project.publications.status(key)` показывает фазу и последнюю ошибку. В фазе `Reserved` уже зафиксированы операция и один резерв. В `Writing` функция `writer(stage)` записывает файлы и возвращает словарь спецификаций. В `Prepared` сохранены ожидаемый манифест с UUID, его хеш и относительный адрес подготовки. После размещения следует `Published`. В `Registered` подтверждены резерв, объект и состав файлов одной транзакцией.
- Для продолжения вызовите `project.publications.recover(key)`. В первых двух фазах повторно передайте `writer`. Если задан `validator=PublicationHandler(name, validate, register)`, для незавершённой операции нужен тот же именованный обработчик с прежним набором функций. Версию включайте в имя. `validate(stage, manifest)` возвращает `True` или `None` при успехе. Необязательная проверка `before_publish(op)` выполняется под блокировкой в `Prepared` перед переносом. Для отказа она должна вызвать исключение. Она не меняет идентичность обработчика. Необязательная функция `register(db, record, manifest)` работает внутри финальной транзакции на переданном соединении. При отказе она должна вызвать исключение. Работа с файлами выполняется вне этой транзакции.
- Для одного UUID и ключа исполнитель держит блокировку Windows рядом с базой. Активная операция вызывает `PublicationBusy`. Файл блокировки остаётся после снятия блокировки и сам по себе не означает занятость. После аварии продолжение запускается явно. Автоматического удаления частично записанных данных нет.
- `project.publications.get(object_id)` возвращает подтверждённый доступный объект после быстрой проверки. Для обнаружения подмены того же размера укажите `verify="full"`. Подтверждённое отсутствие или повреждение блокирует чтение, причина сохраняется. Конфликтующий набор не заменяется.

### Воспроизведение остановки и восстановления

Из корня проекта в Windows с установленной группой `storage` запустите [сквозной пример](tests/integration/test_publication_recovery.py).

```powershell
.\.venv\Scripts\python.exe -I -B tests\integration\test_publication_recovery.py
```

Пример создаёт крошечный граф с JSON и NPZ во временном проекте. Он останавливает собственный дочерний процесс после размещения до регистрации, переносит каталог и дважды запускает восстановление в новых процессах. Проверяются неизменность UUID, ID и хешей, один резерв, одна публикация, один объект и два файла. В конце тест меняет один байт, ожидает отказ чтения и выводит `Tampering detected.`. Временный проект удаляется.

## GEN-001. От графа к сети

[Генератор](docs/tasks/GEN-001.md) строит графы и параметры BPR. Расчёт спроса и равновесия в памяти описан ниже в GEN-002. Для установки в проектную среду на D выполните из корня `.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --no-cache-dir "numpy>=2.1" "h5py>=3.12" "networkx>=3.4"`. Эти три пакета входят в группу `generation`. Импорт основного пакета и открытие проекта не загружают NumPy или NetworkX.

### Четыре графа и восемь сетей

Пример целиком выполняется в Python или Jupyter на Windows. Временный проект удаляется при выходе из блока. Для расчёта в памяти достаточно вызовов `generate_graph` и `generate_bpr`. Восемь строк вывода показывают G, NET, BPR и число дуг. В последних двух строках должно быть 54 дуги.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from transport_equilibrium import Project
from transport_equilibrium.generation import GraphSpec, BprSpec, generate_graph, generate_bpr

specs = [
    GraphSpec("grid", rows=3, cols=4),
    GraphSpec("radial", rings=2, spokes=5),
    GraphSpec("clustered", cluster_sizes=(4, 5, 4)),
    GraphSpec("random", n=20, planar=True, connections=27),
]
roads = [BprSpec(), BprSpec("bottleneck", bottleneck_edges=(0,))]

with TemporaryDirectory() as temp:
    root = Path(temp).resolve()
    cfg = root / "configs/project/default.json"
    cfg.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    cfg.write_text(json.dumps({"schema_version": 1, "paths": {k: k for k in names}}), encoding="utf-8")
    project = Project.open(root)
    project.registry.initialize(project_name="generation")
    api = project.generation
    for spec in specs:
        graph = generate_graph(spec, seed=42)
        saved = api.publish_graph(graph, request_key=spec.family)
        for scenario in roads:
            profile = generate_bpr(graph, scenario, seed=42)
            key = spec.family + "/" + scenario.scenario
            net = api.publish_network(saved.object_id, profile, request_key=key)
            loaded = api.load_network(net.object_id)
            assert loaded.network_hash == profile.network_hash
            print(saved.object_id, net.object_id, loaded.bpr_id, graph.metrics.num_directed_edges)
    assert project.registry.check().ok
```

### Параметры и ограничения

- У сетки задайте `rows` и `cols`, всего от двух узлов. Радиальный граф содержит центр и `rings` колец с `spokes` узлами в каждом, от трёх лучей. В `clustered` задайте кортеж размеров как минимум двух циклов, по три узла или более. Соседние циклы соединены единственным мостом. Для фиксированных семейств изменение seed не добавляет топологий.
- Для `random` укажите `n` и ровно один из параметров `connections`, `range_fraction`, `maximum_fraction`. Доля диапазона отсчитывается от N−1 до максимума. Доля максимума умножается на максимум. Округление до ближайшего целого, ровно половина вверх. Доли вне [0, 1] и недопустимое число соединений вызывают ошибку до записи.
- `planar=None` допускает любой результат, `True` требует планарности, `False` требует непланарности. При N=2 возможно одно соединение. Для N≥3 планарный максимум равен 3N−6, общий максимум равен N(N−1)/2. Непланарный граф на пяти узлах требует K₅, от шести узлов минимальное число связей равно N+3. Генератор начинает с K₃,₃ и подключает остальные узлы.
- Планарный режим делит треугольные грани, сохраняет остов и удаляет лишние связи. Свободный режим дополняет случайное дерево. **Выборка конструктивная и неравномерная**. Она не охватывает все графы с заданными параметрами. Метрика планарности проверяется отдельно от числа пар пересекающихся отрезков на данных координатах. Подсчёт пересечений квадратичен по числу соединений.
- Пары u < v упорядочены лексикографически. Дуги каждой пары идут подряд, сначала u → v, затем v → u. В `graph.metrics` доступны размеры, плотность, степени, мосты, диаметр, связность, планарность и пересечения. Результаты содержат массивы только для чтения.
- Для кандидатов используйте стабильный `candidate`. Адрес генератора PCG64 вычисляется через `child_seed` по семейству, кандидату и попытке для топологии, по хешу топологии, сценарию и кандидату для BPR. `generate_unique(spec, count=..., seed=...)` различает топологии по хешу и ограничивает число попыток на кандидата параметром `max_attempts`. Правила и контрольные значения приведены в [контракте хешей](docs/specifications/generation-hashes.md).
- `BprSpec` поддерживает `constant`, `road_classes`, `random` и `bottleneck`. В классе дороги задаются t0 в минутах, ёмкость в автомобилях в час, α и β. При случайном сценарии равномерные множители от 1−variation до 1+variation применяются к t0, ёмкости, α и β−1. Период составляет час. При `symmetric=True` параметры общие для пары, сужение затрагивает обе дуги. При `False` классы и случайные множители выбираются для каждой дуги, ёмкость обратных направлений дополнительно умножается на `reverse_factor`. В сценарии сужения `capacity_factor` применяется к выбранным дугам. Фактический список доступен в `profile.selected_edges`.
- Схема v5 добавляет `graphs`, `bpr_profiles` и `networks`. Существующие базы обновляются явно через `project.registry.migrations.apply()`. Для одинакового запроса используйте прежний ключ. Повтор с изменёнными входами или попытка сохранить тот же граф либо профиль для этого графа под другим ключом вызывают конфликт. На стадиях Prepared и Published доступны `api.recover_graph(key)` и `api.recover_network(key)`. На более ранних стадиях повторите исходный вызов публикации с теми же входами.
- `api.load_graph("G-0001")` загружает граф, `api.load_network("NET-0001")` возвращает граф и профиль в полях `graph` и `profile`. Чтение сверяет хеши, ссылки, порядок и значения CSV и NPZ. Скалярные строки разрешены только в NPZ с явной схемой метаданных для `schema_version`, `graph_id`, `bpr_id`. Рисунок пока не формируется.

## TOP-001.1. Базовый паспорт графа

[Паспорт версии 1](docs/specifications/graph-passport.md) рассчитывается по готовому графу в памяти. Подходит и граф, полученный через `project.generation.load_graph(graph_id)`. Уровень `basic` доступен с группой зависимостей `generation`. Другие уровни пока вызывают `ValueError`.

```python
import json
from transport_equilibrium.generation.topology import GraphSpec, generate_graph, graph_passport, GraphPassport

graph = generate_graph(GraphSpec("clustered", cluster_sizes=(4, 5, 4)), seed=42)
passport = graph_passport(graph, level="basic")
print(passport.metrics.diameter, passport.bridge_count, passport.r2)
data = passport.to_dict()
assert isinstance(passport, GraphPassport)
assert json.loads(json.dumps(data, allow_nan=False)) == data
```

В примере диаметр равен 8 дорогам. После удаления двух мостов размеры компонент составляют 5, 4 и 4 узла. Из 78 неупорядоченных пар 22 соединены как минимум двумя путями без общих дорог. Поэтому `passport.r2` равно 22/78. Общие вершины у этих путей допустимы. Влияние отдельного моста вычисляется как доля разделённых пар. Влияния нескольких мостов могут перекрываться.

| Поле | Что смотреть |
|---|---|
| `metrics` | Все десять показателей GEN-001, включая вектор степеней по ID, диаметр, математическую планарность и пересечения в данной укладке. |
| `general_fill`, `planar_fill` | Нижняя и верхняя границы числа дорог и фактическая доля диапазона. Для планарной шкалы учитывается измеренная планарность. |
| `degree_stats` | Гистограмма по возрастанию степени, минимум, максимум, среднее, медиана, генеральное стандартное отклонение, коэффициент вариации и доли узлов степеней 1, 2 и от 4. |
| `bridge_details`, `articulation_points` | Мосты по парам ID с размерами частей и числом разделённых пар. Для точек сочленения указано число компонент после удаления вершины. |
| `cycle_rank`, `cyclic_road_fraction`, `cyclic_vertex_fraction` | Число независимых циклов и доли дорог и узлов, принадлежащих хотя бы одному циклу. |
| `bridge_free_component_sizes`, `protected_pairs`, `total_pairs`, `r2` | Размеры компонент без мостов, включая одиночные узлы, числа K и P и доля K/P. |
| `geometry` | Ширина, высота и длины дорог в условных единицах synthetic, площадь в квадратных единицах, число узлов на единицу площади, отношение сторон и вариация длин. |

Паспорт неизменяем. `to_dict()` возвращает отдельные словари и списки. Доли лежат в диапазоне от 0 до 1. В JSON неопределённые значения представлены как `null`. Для шкал поле `reason` различает `zero_range` и `nonplanar`. В геометрии `undefined_reasons` содержит пары имени поля и причины `zero_height` или `zero_area`. При выходе за диапазон float64 возникает `ValueError` с именем показателя.

Входом служит штатно созданный или прочитанный Graph. Функция сверяет массивы, координаты, три хеша, связность, размеры, степени, плотность и мосты. Диаметр, планарность и пересечения уже проверены при создании графа. Вручную подменённые значения этих трёх показателей в допустимых пределах могут остаться незамеченными. Для новых структурных показателей используются два итеративных обхода дорог. Время и память линейны по N + M, отдельно сортируются размеры компонент. Вычисление не создаёт файлов, не обновляет реестр и не меняет прежние хеши или формат metadata.json.

## TOP-001.2.1. Расстояния по дорогам и близость узлов

[Расчёт расстояний](docs/specifications/graph-passport-standard.md) доступен через отдельную функцию `distance_profile(graph)`. Подходит и граф из `project.generation.load_graph(graph_id)`. Один шаг означает прохождение одной физической дороги. Длина на рисунке, время поездки и спрос на результат не влияют. Уровень `standard` целиком пока недоступен.

```python
from transport_equilibrium.generation.topology import GraphSpec, generate_graph, distance_profile

graph = generate_graph(GraphSpec("grid", rows=4, cols=4), seed=42)
result = distance_profile(graph)
assert result.distance_sum == 320 and result.pair_count == 120
assert result.p90 == 4 and result.p95 == 5
assert result.diameter == graph.metrics.diameter == 6
print(result.center_ids, result.closeness.maximizer_ids, result.global_efficiency)
```

В решётке 4×4 между разными узлами есть 120 неупорядоченных пар. Суммарное расстояние составляет 320 шагов, среднее — 8/3 шага. Для 90% пар достаточно четырёх шагов, для 95% — пяти. Радиус равен 4, диаметр — 6. Центральные узлы с ID 5, 6, 9 и 10 также имеют максимальную близость. На других графах эти множества могут различаться.

- `histogram` содержит пары (шаги, число пар узлов). Каждая пара узлов учитывается один раз независимо от числа кратчайших маршрутов. `median` для чётного числа пар усредняет два центральных значения. `p90` и `p95` выбирают наблюдение с округлённым вверх рангом, начиная с единицы. `std` — генеральное стандартное отклонение, `cv` — его отношение к среднему.
- `distance_sums[i]` суммирует расстояния от узла i до всех остальных узлов. `eccentricities[i]` показывает наибольшее из этих расстояний. Узлы с наименьшим эксцентриситетом образуют центр `center_ids`, с наибольшим — периферию `periphery_ids`.
- `closeness.values[i]` равна (N−1) / distance_sums[i]. Список `closeness.maximizer_ids` включает все узлы с минимальной суммой расстояний. Глобальная эффективность `global_efficiency` — среднее обратных расстояний по парам. Для примера она равна 293/600.

Профиль неизменяем. `result.to_dict()` возвращает независимые данные для JSON. Вычислитель сверяет диаметр с `Graph.metrics.diameter` и выполняет один поиск в ширину из каждого узла. Время O(N(N+M)), дополнительная память O(N+M). Для расстояния между двумя конкретными узлами нужен отдельный запрос к графу, поскольку профиль хранит агрегаты.

### TOP-001.2.2. Посредничество дорог и узлов

[Профиль центральности](docs/specifications/graph-centrality.md) показывает, какая доля кратчайших путей проходит через каждый элемент сети. Вклад каждой неупорядоченной пары равен числу её кратчайших путей через элемент, делённому на число всех кратчайших путей этой пары. Для узлов исключаются пары с концом в данном узле. Каждый шаг по дороге имеет единичную стоимость. Фактическая загрузка зависит также от спроса и времени поездки.

```python
from math import isclose
from transport_equilibrium.generation.topology import (
    GraphSpec, generate_graph, centrality_profile, distance_profile,
)

graph = generate_graph(GraphSpec("grid", rows=4, cols=4), seed=42)
bc = centrality_profile(graph)
d = distance_profile(graph)
assert isclose(sum(bc.edges.betweenness), d.distance_sum)
assert isclose(sum(bc.nodes.betweenness), d.distance_sum - d.pair_count)
print(bc.edges.gini, bc.nodes.top10_share)
```

В примере сумма посредничества дорог равна 320, узлов — 200. Джини дорог равен 0,1375. На два из 16 узлов приходится около 26,42% суммы узлового посредничества.

- `CentralityProfile` хранит `topology_hash`, `algorithm="brandes_unweighted_undirected_v1"`, `exact=True`, `nodes` и `edges`. В `betweenness` хранятся суммы вкладов. Узлы идут по возрастанию ID. У дорог `road_endpoints[i]` — пара (u,v), u<v, в лексикографическом порядке. Ей соответствуют дуги 2i и 2i+1. Профиль неизменяем, `bc.to_dict()` даёт независимую копию для JSON.
- `normalized()` делит вектор на `normalization_denominator`. Для дорог это N(N−1)/2, для узлов (N−1)(N−2)/2. При N=2 у узлов результат `None` и `normalization_reason="zero_denominator"`.
- Обе группы включают нули при вычислении минимума, максимума, среднего μ, генерального стандартного отклонения σ, CV = σ/μ и Джини. Для n значений b, отсортированных по возрастанию с индексами от 1, Джини равен Σ(2i−n−1)bᵢ / (n Σbᵢ). Эквивалентный числитель через соседние разности равен Σ i(n−i)(bᵢ₊₁−bᵢ).
- `maximizer_ids` перечисляет по возрастанию все ID в допуске к максимуму. `top10_count` равен k = ⌈n/10⌉, `top10_fraction` равна k/n, `top10_threshold` — k-е значение по убыванию. Для сравнения с порогом и максимумами используется `math.isclose` с обоими допусками 1e−12. В `top10_ids` сначала идут значения строго выше группы порога, по убыванию с группировкой относительно максимума каждой очередной группы. Внутри группы ID возрастают. Остальные места до k занимают наименьшие ID из группы порога. `top10_share` — доля суммы фактически выбранных элементов.
- При нулевой сумме `cv`, `gini`, `top10_share` равны `None` (в JSON `null`), соответствующие поля с суффиксом `_reason` содержат `zero_sum`. Максимизаторы включают все ID, верхняя группа сохраняет k элементов.

Функция принимает граф из `generate_graph` или `load_graph` и один раз проверяет его структуру и хеши, как базовый паспорт. Дорогие проверки диаметра, планарности и пересечений остаются за созданием и загрузкой графа. Алгоритм Брандеса обрабатывает все источники и учитывает все кратчайшие пути. Числа путей — целые Python, доли накапливаются в float64. Для N узлов и M дорог нужны O(N(N+M)) арифметических операций плюс O(N log N + M log M) на сортировку и O(N+M) элементов памяти. Разрядность целых зависит от числа путей.

### TOP-001.2.3. Кластеризация, короткие циклы и объезды

[Профиль кластеризации](docs/specifications/graph-clustering.md) вычисляется в памяти для графа из `generate_graph` или `load_graph`. Он показывает, насколько часто соседи узла соединены между собой и какой кратчайший объезд останется при удалении обеих дуг физической дороги. Все дороги имеют единичную длину в шагах.

```python
from transport_equilibrium.generation.topology import (
    GraphSpec, generate_graph, clustering_profile,
)

graph = generate_graph(GraphSpec("grid", rows=4, cols=4), seed=42)
profile = clustering_profile(graph)
assert profile.clustering.mean == 0
assert profile.triangles.count == 0
assert profile.four_cycles.count == profile.four_cycles.chordless_count == 9
assert profile.detours.three_edges_fraction == 1
assert profile.girth == 4
```

У решётки 4×4 нет треугольников, но каждая дорога входит хотя бы в один из девяти четырёхциклов. Поэтому любую дорогу можно объехать за три шага. У дерева кластеризация также нулевая, а объездов нет.

- `ClusteringProfile` хранит `topology_hash` и `road_endpoints` в порядке физических дорог (u,v), u<v, как в профиле центральности. Узлы идут по ID. Вложенные данные неизменяемы. `profile.to_dict()` возвращает независимую копию для JSON.
- В `clustering.local_coefficients` записана доля связанных пар соседей узла. При степени меньше двух коэффициент равен нулю. `mean` включает все узлы, `eligible_mean` учитывает только степени от двух. Для пустой группы результат равен `None` с причиной `no_eligible_nodes`. Также доступны медиана, генеральное стандартное отклонение, максимум, доля нулей и транзитивность — утроенное число треугольников, делённое на сумму чисел пар соседей. При нулевом знаменателе транзитивность равна нулю.
- `triangles` и `four_cycles` содержат число циклов, участия `per_node`, `per_edge` и доли охваченных узлов и дорог. Поворот и обратный обход сохраняют цикл. В K₄ три разных четырёхцикла. Диагонали исключены из периметра. Число контуров хотя бы с одной хордой `chorded_count` равно сумме C(Tₑ,2) по дорогам минус утроенное число полных четвёрок, где Tₑ — число треугольников через дорогу. Остальные контуры составляют `chordless_count`.
- `detours.classes` для каждой дороги содержит один из классов `triangle_detour` (2 шага), `quadrilateral_detour` (3), `long_detour` (от 4), `no_detour` (мост). При участии в обоих типах циклов выбирается кратчайший объезд. Доли классов — `two_edges_fraction`, `three_edges_fraction`, `long_fraction`, `unavailable_fraction`. Покрытие хотя бы одним типом коротких циклов даёт `short_cycle_edge_coverage`, обоими — `both_cycle_edge_coverage`.
- Обхват `girth` равен длине кратчайшего простого цикла. Для дерева он равен `None` с причиной `acyclic`. При отсутствии циклов длины 3 и 4 на графе с циклами поиск в ширину занимает до O(N(N+M)) времени. На плотных сетях подсчёт полных четвёрок может потребовать O(M²) времени. Дополнительная память составляет O(N+M) элементов. Все циклы в памяти не сохраняются.

### TOP-001.2.4.1. Районы графа и межрайонный спрос

Для графа из `generate_graph` или `load_graph` функция `planted_partition` восстанавливает районы по размерам колец `clustered` и сверяет все дороги с рецептом. Для остальных семейств она возвращает `None`. Свои районы можно задать через `make_partition`. Передавайте списки или кортежи групп, внутри которых каждый узел указан встроенным целым ID ровно один раз во всём разбиении.

```python
from transport_equilibrium.generation.topology import (
    GraphSpec, generate_graph, make_partition, planted_partition,
)
from transport_equilibrium.generation.demand import DemandSpec, generate_demand

graph = generate_graph(GraphSpec("clustered", cluster_sizes=(8, 8)), seed=42)
partition = planted_partition(graph)
assert partition is not None
manual = make_partition(graph, groups=[list(range(15, 7, -1)), list(range(8))])
assert manual.partition_hash == partition.partition_hash
if partition.topology_hash != graph.topology_hash or partition.group_count < 2:
    raise ValueError("Разбиение не подходит для межрайонного спроса")
spec = DemandSpec("intercluster", q=4800, active_pairs=240,
                  strength=3, clusters=partition.groups)
demand = generate_demand(graph, spec, seed=42)
assert abs(demand.matrix[:8, 8:].sum() - 2299.811726784686) < 1e-8
```

Здесь два района по восемь узлов. Из первого во второй за час направляется около 2299,81 автомобиля из общего спроса 4800. Проверяйте `topology_hash` до передачи `groups` в `DemandSpec`, поскольку сами группы не содержат привязки к графу. Для `intercluster` нужны минимум два района. Разбиение само по себе допускает один район, одиночные узлы и несвязные группы.

Неизменяемый `GraphPartition` хранит группы по возрастанию минимального ID, внутри групп ID возрастают. Метка `labels[v]` задаёт номер группы узла v с нуля. Поле `kind` указывает происхождение (`planted` или `custom`). Одинаковые метки на одной топологии дают одинаковый `partition_hash` при любом порядке ввода и происхождении. Метод `to_dict()` возвращает независимую копию для JSON.

### TOP-001.2.4.2. Характеристики районов и межрайонные связи

Функция `community_profile` измеряет [структуру заданных районов](docs/specifications/graph-communities.md) на неориентированном графе. Можно передать результат `planted_partition` или `make_partition` для той же топологии. Для каждой физической дороги учитывается одна пара концов (u,v), u<v.

```python
from math import isclose
from transport_equilibrium.generation.topology import (
    GraphSpec, generate_graph, planted_partition, community_profile,
)

graph = generate_graph(GraphSpec("clustered", cluster_sizes=(8, 8)), seed=42)
partition = planted_partition(graph)
profile = community_profile(graph, partition, resolution=1.0)
assert profile.diagonal == (8, 8)
assert profile.connections[0].roads == profile.connections[0].bridges == ((0, 12),)
assert profile.summary.inter_bridge_count == 1
assert all(isclose(group.conductance, 1 / 17) for group in profile.groups)
assert isclose(profile.modularity, 15 / 34)
```

Два кольца соединяет единственная дорога (0,12). Для каждого района восемь внутренних дорог и одна граничная дают сумму степеней 17. Обе границы содержат один и тот же мост, поэтому в сводке он учтён один раз.

- `CommunityProfile.summary` содержит статистику размеров районов с генеральным стандартным отклонением, долю крупнейшего района, числа одиночных и несвязных районов, внутренних и межрайонных дорог, долю межрайонных дорог и число межрайонных мостов.
- `groups[c]` описывает район с номером c. Связность определяется только по внутренним дорогам. Вектор `external_degrees` индексируется по ID узла. Концентрация выходов равна наибольшей внешней степени района, делённой на число граничных дорог b. При сумме степеней K и числе дорог сети M внешняя доля равна b/K, проводимость равна b/min(K, 2M−K).
- Матрица B хранится разреженно. `diagonal[c]` даёт число внутренних дорог L. Каждая запись `connections` содержит номера районов `source < target`, число дорог `road_count`, их пары концов и мосты между районами. B симметрична, отсутствующие пары имеют значение 0. Порядок номеров не задаёт направление поездки.
- Модулярность равна сумме L/M − γ(K/(2M))² по районам. Положительное конечное `resolution` задаёт γ. При изменении γ меняется оценка разбиения, группы сохраняются. Отрицательные оценки допустимы.
- Для одиночного узла плотность равна `None` с причиной `singleton`. Для единственного района концентрация выходов и проводимость равны `None` с причинами `no_boundary_edges` и `zero_denominator`. Причины доступны в полях с суффиксом `_reason`. Все записи неизменяемы, `to_dict()` даёт независимую копию для JSON.

### GEN-005. Сводка характеристик графа

В [ноутбуке генерации графа](notebooks/01_generation/01_graph_generation.ipynb) базовая таблица появляется под схемой до публикации. Переключатели `DISTANCES`, `CENTRALITY`, `CLUSTERING`, `COMMUNITIES` добавляют разделы для нового графа или загруженного по `GRAPH_ID`. Для просмотра без записи задайте `PUBLISH = False`. Точные расчёты на больших сетях могут занять много времени.

```python
from math import isclose
from transport_equilibrium.generation.topology import GraphSpec, generate_graph, describe_graph

graph = generate_graph(GraphSpec("clustered", cluster_sizes=(8, 8)), seed=42)
report = describe_graph(
    graph, distances=True, centrality=True, clustering=True, communities=True,
)
assert report.basic.bridge_count == 1
assert report.communities.summary.inter_edges == 1
assert isclose(report.communities.modularity, 15 / 34)
data = report.to_dict()
```

`describe_graph(graph)` возвращает неизменяемый `GraphReport` с базовым паспортом. Отключённые профили равны `None`. Для районов `communities_reason` содержит `disabled` при выключенном разделе, `no_partition` при отсутствии разбиения и `None` при успехе. Вызов `describe_graph(graph, communities=True, partition=manual)` использует явное разбиение той же топологии в приоритетном порядке. Без него районы берутся из рецепта `clustered`. Полный словарь независим от профилей. Округление применяется только в таблице. Сводка не создаёт записей в реестре.

## GEN-002. Спрос и равновесие в памяти

[GEN-002](docs/tasks/GEN-002.md) использует группу зависимостей `generation`. Пример работает в Python и Jupyter без БД и записи файлов. Для загруженной сети можно взять `graph = loaded.graph` и `roads = loaded.profile`.

```python
from transport_equilibrium.generation import GraphSpec, BprSpec, generate_graph, generate_bpr
from transport_equilibrium.generation.demand import DemandSpec, generate_demand
from transport_equilibrium.equilibrium import SolverSettings, solve, validate_solution

graph = generate_graph(GraphSpec("grid", rows=3, cols=4), seed=42)
roads = generate_bpr(graph, BprSpec(), seed=42)
spec = DemandSpec("uniform", q=2000, active_fraction=0.25)
demand = generate_demand(graph, spec, seed=42)
settings = SolverSettings(relative_gap=1e-4, max_iterations=1000)
result = solve(graph, roads, demand, settings=settings)
audit = validate_solution(graph, roads, demand, result)
print(result.reason, result.iterations, result.relative_gap, result.max_load)
if result.accepted and audit.ok:
    print("Первые четыре дуги", result.flow[:4])
else:
    print(result.detail, audit.issues)
```

### Как задать поездки

Строки `demand.matrix` — отправления, столбцы — прибытия. Матрица float64 имеет нулевую диагональ. Q измеряется в автомобилях за один час. Для своей матрицы используйте `demand_from_matrix(graph, matrix)` из `generation.demand`. Одну матрицу можно применять к разным BPR той же топологии.

Укажите ровно один параметр, `active_pairs` или `active_fraction` от N(N−1). Число пар округляется до ближайшего целого, половина вверх. Для Q > 0 нулевая поддержка отклоняется. Для нулевого контроля задайте Q = 0 и ноль пар. При смене только положительного Q сохраняются пары и пропорции с точностью float64.

| Рисунок | Логарифмический вес пары i → j |
|---|---|
| uniform | 0 |
| to_center | −strength × расстояние от j до центра / максимальное расстояние до центра |
| from_center | Та же формула для i |
| intercluster | strength для разных кластеров и 0 внутри |
| distance_decay | −strength × расстояние между i и j / диаметр множества координат |

Расстояния евклидовы в координатах графа. Центр задаётся индексом `center` или определяется минимумом суммы расстояний до узлов с выбором первого при равенстве. Для межкластерного спроса передайте `clusters` как кортеж кортежей индексов с полным непересекающимся покрытием.

Логарифмические веса действуют дважды. Сначала к ним добавляется независимый шум Гумбеля и выбирается нужное число наибольших значений без возвращения. Затем для выбранных пар к исходным логарифмическим весам прибавляется `spread` × стандартная нормальная величина. Экспоненты нормируются на Q. Параметры по умолчанию — strength = 3 и spread = 0. Для выбора и весов используются разные потоки PCG64 с адресом `["demand", topology_hash, pattern, candidate, role]` и ролями `support`, `weights`.

В `demand.metrics` доступны сумма, число и доля активных пар, суммы по строкам и столбцам, индекс концентрации Σ(Dᵢⱼ/Q)², асимметрия Σ|Dᵢⱼ−Dⱼᵢ|/(2Q) и средневзвешенная длина поездки. При Q = 0 эти показатели равны нулю. Для двух положительных сумм вызовите `generate_pair(graph, spec, evening_q=3000, seed=42)`. Вечерняя форма — транспонированная утренняя с масштабированием на новую сумму. Ссылка `evening.transpose_of` содержит хеш утренней матрицы.

### Как читать результат

Метод Франка — Вульфа v1.0.0 начинает с назначения всего спроса по кратчайшим маршрутам при свободных временах. На каждом шаге Дейкстра строит дерево для каждого активного источника по текущим временам. При равенстве расстояний первым обрабатывается меньший индекс узла, предшественник меняется только при строгом улучшении. Шаг на [0, 1] выбирается по знакам производной на концах и бисекцией до ширины 10⁻¹². Функционал Бекмана равен Σ t₀ x [1 + α(x/c)ᵝ/(β+1)].

- `total_cost` = Σ xₑ tₑ(xₑ), `shortest_cost` = Σ Dᵢⱼ dᵢⱼ по кратчайшим текущим временам. Обе величины в автомобиле-минутах. Относительный разрыв равен их разности, делённой на total_cost, при нулевом спросе он равен нулю. Для положительного Q разрыв ниже −64 × eps(float64) × N отклоняется. Порог сходимости 10⁻⁴, максимум 1000 обновлений. Начальное назначение — шаг 0. После последнего обновления разрыв пересчитывается.
- `max_load` и `mean_load` — максимум и среднее x/c по всем дугам. `mean_delay` = Σ xₑ(tₑ−t₀ₑ)/Q в минутах на поездку, при нулевом спросе 0. Загрузка выше единицы допускается функцией BPR. Время решения без последующего аудита хранится в `elapsed_seconds`.
- `by_source[s,e]` — поток источника s на дуге e. В памяти хранятся текущие назначения размера N × E без истории итераций. Независимая проверка использует NetworkX и отдельно пересчитывает стоимости, разрыв, сумму по источникам и баланс каждого источника относительно его строки D. Допуск баланса источника в узле — 10⁻⁸ + 10⁻¹⁰ × модуль требуемого нетто-потока. Для общего баланса масштаб равен Q.
- Проверяйте `accepted` и `validation.issues`. Непрошедшее решение сохраняет доступный поток, причину, подробности и вычислимые метрики. Причины отказа включают `iteration_limit`, `negative_gap`, `no_progress`, `numerical_error` и `validation_failed`. Неопределимые при переполнении величины имеют значение `None`. Некорректные графы, недостижимые пары и непредставимая в float64 поддержка спроса вызывают ошибку. [Хеши и ключ расчёта](docs/specifications/generation-hashes.md) разделяют постановку, фактическое решение и настройки.

### Контрольная серия

Из корня выполните `.\.venv\Scripts\python.exe -I -B tests\integration\test_assignment_series.py`. [Сценарий](tests/integration/test_assignment_series.py) выводит все 24 строки с причинами остановки, разрывами, числом шагов, загрузкой и невязкой. Используются seed 42, доля пар 0,25, сетка 3×4, радиальный граф с двумя кольцами и пятью лучами, кластеры 4+5+4, постоянный BPR и сужение первой пары дуг до 40% ёмкости, равномерный спрос и тяготение к центру, Q = 2000 и 8000.

В проверенном окружении приняты 23 из 24 решений. Радиальная сеть с сужением, спросом к центру и Q = 8000 остановилась на 1000 шагах с разрывом 0,000118703. Порог остался 0,0001. Отдельная пара на кластерном графе с постоянным BPR прошла проверку утром и вечером.

## GEN-003. Возобновляемая серия

[GEN-003](docs/tasks/GEN-003.md) использует зависимости `generation` и схему SQLite v6. При переходе с v5 выполните `project.registry.migrations.apply()` для выбранного проекта. Пример создаёт одноразовый проект и удаляет его при выходе из контекста. В постоянном проекте сохраните строку `str(run.run_id)`. После перезапуска достаточно открыть тот же проект по абсолютному пути и вызвать `project.generation.resume(run_id)`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from transport_equilibrium import Project
from transport_equilibrium.generation import GraphSpec, BprSpec

from transport_equilibrium.generation.series import GenerationRecipe, GraphGroup, DemandGroup
from transport_equilibrium.generation.demand import DemandSpec

recipe = GenerationRecipe(
    graphs=(GraphGroup(GraphSpec("grid", rows=3, cols=4)),),
    profiles=(BprSpec(), BprSpec("bottleneck", bottleneck_edges=(0,))),
    demands=(DemandGroup(DemandSpec("to_center", 2000, active_fraction=.25), evening_q=3000),),
    seed=42, block_size=2,
)

with TemporaryDirectory() as temp:
    root = Path(temp).resolve()
    cfg = root / "configs/project/default.json"
    cfg.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    cfg.write_text(json.dumps({"schema_version": 1, "paths": {k: k for k in names}}), encoding="utf-8")
    project = Project.open(root)
    api = project.generation
    preview = api.preview(recipe)
    assert preview.jobs == 4 and not project.registry.path.exists()
    project.registry.initialize(project_name="series")
    run = api.start(recipe, request_key="research/001")
    progress = api.resume(run.run_id, max_jobs=2)
    progress = api.resume(run.run_id)
    audit = api.audit(run.run_id)
    print(audit.statuses, audit.failures, audit.deficit)
    for sid in audit.sample_ids:
        sample = api.load_sample(sid)
        print(sid, sample.network_id, sample.row_index, sample.sample_hash)
    assert audit.published == 4 and project.registry.check().ok
```

- Предпросмотр строит графы, параметры дорог и спрос в памяти. Существующие входы проверяются в режиме чтения. Для готовой сети используйте `GraphGroup("NET-0001")` и `profiles=()`, для графа с двумя сетями — `GraphGroup("G-0001", networks=("NET-0001", "NET-0002"))`. В группе можно переопределить общие `profiles`. Совместимость проверяется до создания RUN.
- `GraphGroup.count` и `DemandGroup.count` задают квоты кандидатов с нулевой нумерацией внутри группы. Профиль использует адрес 0 своего сценария. Для каждого DEM решается задача на каждой выбранной NET графа. В паре обе матрицы имеют общий PAIR, вечерний спрос строится транспонированием и масштабированием. Метка `regime` задаётся автором, по умолчанию medium.
- `preview.requested` учитывает квоты до удаления повторов, `jobs` — размер очереди. `duplicates` считает столкновения топологий при попытках, повторные сети и сценарии спроса. `deficit` показывает недобор задач. Оценка `estimated_bytes` включает массивы OD, решений, свидетельств и строк HDF5 для одной попытки, без служебных данных и временных копий.
- Ограничения серии составляют 100 000 запрошенных задач, 4096 узлов, 32 млн элементов свидетельства, до 4096 строк блока и 512 МиБ основных массивов одного блока по консервативной оценке. Лимит попыток графа до 1000. Для солвера `max_attempts` от 1 до 100, по умолчанию 2 с учётом первой попытки.
- `start` закрепляет ключ за рецептом и планом до запуска солвера. SQLite хранит очередь, история попыток включает исходные настройки и диагностику. В `data/work/generation/RUN-XXXXXX/` находятся request.json, plan.json, снимок state.json, рабочие DEM и решения с потоками по источникам. Для продолжения сохраняйте рабочие файлы. При переносе копируйте проект вместе с реестром и данными после остановки исполнителя.
- Один исполнитель на RUN. `max_jobs` ограничивает число обрабатываемых заданий за вызов. Полные блоки публикуются по мере накопления, остаток после завершения очереди сети. При прерывании повторите `resume`. Незавершённое вычисление в состоянии running повторяется в рамках той же попытки, solved проходит независимую проверку. Конфликт активной публикации допускает последующее продолжение.
- В `audit.jobs` доступны факторы и результаты, в `audit.attempts` — история, в `audit.sample_ids` — ID опубликованных образцов в порядке JOB. `audit.deficit` равен разности квоты и числа публикаций. Для отказов iteration_limit вызовите `api.retry_failed(run.run_id, max_iterations=3000)`, затем `api.resume(run.run_id)`. Допуски и входы сохраняются. Новые образцы получат отдельные блоки. Подробности адресного чтения приведены в [контракте хешей](docs/specifications/generation-hashes.md).

## DATA-001.1. Предварительный отбор образцов

В окружении с зависимостями `[generation]` используйте открытый проект и ID серии. Чтобы воспроизвести пример во временном проекте, вставьте код внутрь блока `with TemporaryDirectory()` из [контрольного примера GEN-006](#воспроизведение-контрольной-серии) после получения `final`, сохранив отступ блока.

```python
from transport_equilibrium.datasets import DatasetSpec, SampleFilter

spec = DatasetSpec(
    name="mixed_12", run_ids=[rid],
    filters=SampleFilter(families=["grid", "radial", "clustered"], max_relative_gap=1e-4),
    selection="stratified", stratify_by="family",
    quotas={"grid": 4, "radial": 4, "clustered": 4}, seed=42,
)
preview = project.datasets.preview(spec, batch_size=2)
print(preview.selected_count, preview.deficit, preview.can_publish)
print(preview.quotas, preview.statistics.families)
print([str(oid) for oid in preview.sample_ids])
if preview.sample_ids:
    exact = DatasetSpec("exact", sample_ids=preview.sample_ids, deduplication="sample_id")
    assert project.datasets.preview(exact).sample_ids == preview.sample_ids
```

После повтора в control24 ожидаются 12 SMP, по четыре на семейство. При квотах 8/8/8 до повтора доступны 23 из 24, не хватает одного radial. Проверьте `preview.quotas["radial"].deficit`. Дефицит сохраняется, даже когда в других категориях есть запас. `preview.to_dict()` возвращает независимые данные для JSON.

Укажите либо `run_ids`, либо `sample_ids`. После фильтров для одинаковых постановок по умолчанию остаётся SMP с наименьшим разрывом, при равенстве с меньшим номером. Для случайной выборки задайте `selection="random", size=10, seed=42` без квот и `stratify_by`. Для всех представителей оставьте режим `all` без seed. Пары учитываются по сети и PAIR, стороны выбираются независимо. Число E означает направленные дуги. Для перегрузки используйте `SampleFilter(max_load_min=1, max_load_min_inclusive=False)`. Показатели решения при отборе документируйте как условие эксперимента и исключайте из входных признаков модели.

Просмотр читает один снимок реестра, хранит представителей в памяти и не создаёт DS. Повторный вызов видит новые публикации. `can_publish` означает непустой состав без дефицита. Для сохранения после проверки состава используйте отдельный вызов `publish` ниже. Подробнее в [спецификации](docs/specifications/datasets.md).

## DATA-001.2.2. Сохранение просмотренного состава

В том же проекте после проверки `preview` выполните следующий код. В примере контрольной серии поместите его внутрь того же блока временного проекта. Для постоянного результата выберите постоянный проект с актуальным реестром. Вызов явно сохраняет DS.

```python
if preview.can_publish:
    result = project.datasets.publish(preview, request_key="mixed_12_v1")
    print(result.dataset_id, result.sample_count, result.dataset_hash, result.reused)
    print(result.to_dict())
else:
    print(preview.reasons, preview.deficit, preview.quotas)
```

Публикация сохраняет просмотренные SMP и исходный отчёт, даже если исходный RUN уже пополнился. Проверяются реестровые связи, условия отбора, статистика, файлы графа, сети и блока, спрос и поток каждой выбранной строки. На время проверки объёмных файлов SQLite не держит транзакцию записи. DS доступен в реестре после успешного завершения регистрации.

Сохраните ключ запроса вместе с условиями эксперимента. Для повтора с тем же просмотренным снимком используйте прежний ключ. При успешной предыдущей регистрации проверяется пакет и точный состав, возвращаются прежний DS и `reused=True`. Изменение имени, отчёта, условий или состава требует нового ключа. Другой ключ создаёт отдельный DS даже для прежнего снимка.

Если операция занята, дождитесь её завершения. При сбое устраните причину и повторите вызов с тем же снимком и ключом. Для незавершённой операции нужен исправный план. Не удаляйте временные каталоги и записи вручную.

## DATA-001.2.3. Восстановление по ключу

Сохраните ключ до первого вызова `publish`. После перезапуска Python откройте тот же проект с актуальным реестром. Подставьте его корень и исходный ключ. Временный проект из примера control24 существует только до выхода из блока `TemporaryDirectory`.

```python
from transport_equilibrium import Project

from pathlib import Path
project = Project.open(Path.cwd().resolve())
result = project.datasets.recover(request_key="mixed_12_v1")
print(result.dataset_id, result.sample_count, result.created_at, result.reused)
```

Метод завершает только существующую операцию. Для незарегистрированного DS он использует сохранённый план, сохраняет ID, время, отчёт и точный состав выборки. При успешном завершении регистрации возвращает `reused=False`. Если регистрация уже завершилась, проверяет конечный пакет и индекс и возвращает прежний DS с `reused=True`. Источники зарегистрированного DS заново не проверяются. Для проверки источников по ID используйте `load` ниже.

- Если резерв не успел зафиксироваться, незавершённой операции нет. Проверьте проект и ключ. Для новой публикации потребуется исходный просмотр или новый явный отбор.
- В `Reserved` и `Writing` создаётся новая временная область. В `Prepared` проверяется подтверждённый пакет рядом с целью или уже перенесённый каталог. Чужая или неполная цель блокирует перенос. В `Published` повторно проверяются пакет и источники до регистрации.
- При `PublicationBusy` дождитесь завершения активного владельца и повторите вызов с тем же ключом. При утрате плана или повреждении подтверждённых данных сохраните файлы и текст ошибки. Не удаляйте журнал SQLite, каталог подготовки и файл блокировки.
- Только если первое чтение при явном восстановлении возвращает `SQLITE_READONLY_ROLLBACK`, существующая база открывается в режиме `rw` для штатного отката средствами SQLite. Затем повторяется проверка в режиме чтения. Для этого нужны права записи.

Испытания проверяют остановку процесса на локальной файловой системе. Поведение при потере питания или отказе накопителя не проверено.

## DATA-001.3.1. Открытие DS и чтение метаданных

После перезапуска укажите корень проекта с проверенной схемой начиная с v7 и ID, полученный при публикации. Для примера с временным проектом выполните вызовы внутри того же блока `TemporaryDirectory`, пока каталог существует.

```python
from transport_equilibrium import Project

from pathlib import Path
project = Project.open(Path.cwd().resolve())
dataset = project.datasets.load("DS-0001")
print(dataset, dataset.created_at, dataset.statistics.unique_graphs)
print(dataset.report.to_dict(), dataset.sample_ids[:5])
assert len(dataset) == dataset.sample_count
assert dataset.sample_ids[0] in dataset.sample_ids

for row in dataset.iter_metadata(batch_size=32):
    print(row.sample_id, row.run_id, row.family, row.nodes, row.edges, row.q)

verified = project.datasets.load(dataset.dataset_id, verify="full")
assert verified.publication_hash == dataset.publication_hash
```

- По умолчанию `standard` проверяет регистрацию, манифест, контрольные суммы и содержимое пакета DS, четыре логических отпечатка, точный состав, доступность источников по реестру, условия отбора и статистику. Физические повреждения исходных графов, сетей и HDF5 этот режим может пропустить.
- Для проверки перед экспериментом используйте `full`. Он дополнительно проверяет файлы уникальных G, NET, BLK и выбранные строки, затем повторно сверяет реестр. Оба режима работают только на чтение, без запуска решателя, восстановления и изменения статусов. Для незавершённой публикации предусмотрен отдельный вызов `recover`.
- `Dataset.spec` и `Dataset.report` сохраняют исходные условия и отчёт, включая повторы и квоты. Пополнение RUN не меняет состав DS. Явный источник `spec.sample_ids` может быть шире выборки. В `sample_ids` и `sample_hashes` позиции совпадают, номера SMP возрастают. Отрицательные позиции отсчитываются с конца, срез возвращает кортеж. Принадлежность проверяйте типизированным ObjectId SMP.
- `iter_metadata` возвращает по одной записи `DatasetMetadata` с полями каталога GEN-006, числом узлов и числом направленных дуг. `batch_size` по умолчанию 1000, допустимы целые от 1 до 2³¹−1 без bool. Каждая порция проверяется в новом снимке SQLite. Соединение закрывается до выдачи первой записи порции. Изменения после проверки возможны. При потере связи или членства проверяемого SMP обход останавливается с ошибкой.
- Индекс занимает 40 × K байт полезных данных. При открытии временно нужны дополнительные структуры O(K). Отдельно учитывайте спецификацию, отчёт, разбор планов RUN и память текущей порции. Сохранение строк в пользовательском списке увеличивает расход памяти.

Подробнее в [контракте доступа](docs/specifications/dataset-access.md). Чтение массивов отдельных задач описано ниже.

## DATA-001.3.2.1. Чтение отдельной транспортной задачи

Для открытого `dataset` из предыдущего примера выберите задачу по позиции или идентификатору участника.

```python
from transport_equilibrium.datasets import DatasetSample

sample = dataset[0]
last = dataset[-1]
same = dataset.load_sample(str(sample.sample_id))
assert isinstance(sample, DatasetSample)
assert same.sample_hash == sample.sample_hash

graph, bpr = sample.network.graph, sample.network.profile
Q, x = sample.demand, sample.equilibrium_flow
assert Q.shape == (len(graph.node_id),) * 2
assert x.shape == (len(graph.edge_id),)
assert (graph.edge_id == bpr.edge_id).all()
print(sample, Q.nbytes + x.nbytes)

for item in dataset.iter_samples():
    print(item.sample_id, item.network_id, item.row_index)
```

Позиции от `-len(dataset)` до `len(dataset)-1` следуют порядку `sample_ids`. За пределами диапазона возникает `IndexError`. Для `bool`, дробных позиций и срезов самого Dataset возникает `TypeError`. Срезы индекса по-прежнему доступны. `load_sample` принимает каноническую строку SMP или ObjectId этого типа. Поиск участника занимает O(log K). Для корректного SMP вне состава DS возникает `LookupError`.

В матрице Q строки соответствуют отправителям, столбцы — получателям. Вектор x содержит равновесные потоки в порядке направленных дуг графа и профиля BPR. Оба массива имеют тип float64. Диагностика решения доступна через `sample.diagnostics`, исходные факторы генерации — через `sample.metadata`. Поля полученной задачи доступны после закрытия файлов. Исходные данные защищены от записи. Для эксперимента используйте `Q.copy()`. При изменении спроса прежний поток относится к исходной задаче.

Каждый вызов и каждый шаг `iter_samples()` заново сверяет членство и связи в реестре, закрывает соединение, проверяет граф и сеть и читает одну строку блока вместе с её метаданными. Ошибка останавливает обход. Для проверки всех байтов блока откройте DS с `verify="full"`. Одиночное чтение может не выявить повреждение другой строки. Между шагами нет кэша сетей и предзагрузки.

Полезная нагрузка Q и x составляет `8 × (N² + E)` байт на задачу. Дополнительно нужны память для сети, индекса DS, временной проверки и объектов, которые сохраняет пользователь. Преобразование итератора в список удерживает все задачи в памяти.

## DATA-001.3.2.2. Чтение задач пакетами

Для уже открытого `dataset` используйте `iter_batches()`. По умолчанию в пакете до 32 задач. Например, при 100 участниках получатся кортежи длины 32, 32, 32 и 4.

```python
count = 0
for batch in dataset.iter_batches(batch_size=32):
    for sample in batch:
        assert sample.sample_id == dataset.sample_ids[count]
        assert sample.sample_hash == dataset.sample_hashes[count]
        count += 1
    print(len(batch), batch[0].sample_id, batch[-1].sample_id)
    del sample, batch
assert count == len(dataset)
```

- При вызове проверяется положительное целое `batch_size`. Для нуля и отрицательных целых возникает `ValueError`, для `bool` и других типов — `TypeError`. Размер фактической порции ограничен остатком DS. При B=1 выдаются кортежи из одной задачи.
- Каждый `next` готовит один пакет в порядке индекса. В пакете могут быть разные размеры Q и x. Новый обход начинается с первого SMP. Если проверка одной строки не проходит, весь текущий пакет отклоняется и обход прекращается. Уже полученные задачи остаются доступными.
- На пакет используется один снимок реестра. После закрытия SQLite граф и сеть каждого ID загружаются по одному разу, общие объекты защищены от записи. Каждый нужный блок HDF5 открывается один раз для проверки атрибутов и последовательного чтения выбранных строк. На границе пакетов проверки повторяются. Для выявления повреждений вне выбранных строк используйте `load(..., verify="full")`.
- Память только для Q и x составляет `8 × Σ(Nᵢ² + Eᵢ)` байт. Для крупных задач начните с B=1 и измерьте пик с учётом графов, профилей и рабочих массивов. В примере `del` освобождает пользовательские ссылки до получения следующего кортежа. Сохранение пакетов в списке удерживает все задачи в памяти.

## DATA-001.3.3.1. Логический аудит DS

Для зарегистрированного набора `result.dataset_id` можно проверить пакет и получить сводку без загрузки транспортных задач.

```python
import json

service = project.datasets
quick = service.audit(result.dataset_id, level="quick")
audit = service.audit(result.dataset_id, max_issues=20)
print(quick.ok, audit.ok, audit.checks.membership, audit.counts.expected_samples)
print(audit.counts.error_count, audit.omitted_issues)
for issue in audit.errors:
    print(issue.code, issue.object_id, issue.message, issue.affected_count)
text = json.dumps(audit.to_dict(), ensure_ascii=False, allow_nan=False)
```

- `quick` проверяет регистрацию, манифест с SHA-256, имена и размеры файлов и оба заголовка NPY. K берётся из согласованных описаний массивов и записи DS. Замена полезных байтов без изменения размера может остаться незамеченной.
- `standard` по умолчанию дополнительно проверяет SHA-256 четырёх файлов, документы, индексы, логические хеши, состав в обе стороны, метаданные источников, ограничения отбора и статистику. Используются два снимка SQLite в режиме чтения с проверкой привязок до и после чтения пакета. Общего атомарного снимка файлов и реестра нет. Память зависит от размера состава, документов и связанных планов RUN.
- Оба уровня оставляют физические проверки в состоянии `skipped`. Повреждение HDF5 при неизменных метаданных выявляет `service.load(result.dataset_id, verify="full")`. Для накопления диагностики по независимым источникам используйте `audit(level="full")`.
- Неизвестный корректный DS даёт отрицательный отчёт. При недоступном реестре возникает исключение. `failed` означает выявленное нарушение, `blocked` — нехватку достоверных данных. При любом из этих статусов обязательной группы `ok=False`. Аудит ничего не исправляет.
- `max_issues` ограничивает число сохранённых ошибок и предупреждений вместе, по умолчанию 1000. Сначала сохраняются ошибки. Счётчики учитывают все установленные проблемы, `truncated` и `omitted_issues` показывают усечение. Для общей зависимости приводится до 20 примеров SMP. Сохранение JSON остаётся на усмотрение пользователя.

## DATA-001.3.3.2. Полный аудит перед использованием DS

Для опубликованного `result.dataset_id` в том же проекте проверьте целостность выборки и сверьте её идентичность перед дальнейшей работой.

```python
import json

dataset_id = result.dataset_id
audit = project.datasets.audit(dataset_id, level="full", max_issues=1000)
print(audit.summary())
text = json.dumps(audit.to_dict(), ensure_ascii=False, allow_nan=False)
if audit.level != "full" or not audit.ok:
    raise RuntimeError("Выборка не прошла полный аудит")
dataset = project.datasets.load(dataset_id)
if (dataset.project_id, dataset.publication_hash) != (audit.project_id, audit.publication_hash):
    raise RuntimeError("Изменился проект или снимок выборки")
assert audit.counts.passed_samples == len(dataset)
```

- `full` включает проверки `standard`. После проверки источников G и NET с BPR аудит вычисляет SHA-256 каждого нужного HDF5 целиком, открывает контейнер один раз и читает только выбранные строки. На время чтения файлов SQLite закрыт. После обхода проверяются доступные признаки изменения файлов и привязки реестра в третьем снимке.
- `summary()` работает на всех уровнях без нового обращения к проекту. Для полного аудита с известным K > 0 покрытие равно `checked_samples / K`, доля успешных строк равна `passed_samples / K`. Проверенные строки делятся на успешные и повреждённые. Если строку нельзя проверить, она учитывается один раз в `blocked_samples`.
- Даже 100% успешных строк не гарантируют `ok=True`. Например, изменённый байт вне выборки нарушает контрольную сумму всего блока. При безопасной структуре проверка выбранных строк продолжится. Ошибка общего объекта указывает число зависимых участников DS, которое может превышать число повреждённых строк.
- При отказе изучите `audit.errors`, `audit.checks` и `audit.omitted_issues`. Ничего не исправляется автоматически. Аудит подтверждает целостность на момент проверки. Оценка качества данных и численная верификация равновесия выполняются отдельно.
- Помимо индекса, плана зависимостей и ограниченного отчёта, требуются память для текущих G и NET, буферы хеширования и HDF5, одна строка Q и x и временные массивы валидации. Не сохраняются все транспортные задачи.

## PROTO-001.1. Один шаг Flat MLP на CPU

[Прототип](prototypes/flat_cpu.py) работает в памяти на двух искусственных матрицах спроса для одной цепочки. База, архив и SPL не требуются. Он находится за пределами устанавливаемого пакета. В текущем проекте для пробы подготовлено отдельное окружение `.venv-proto` с Python 3.13.12, NumPy 2.5.5, PyTorch 2.16.0+cpu и pytest 9.2.0. Из корня проекта в PowerShell выполните

```powershell
$cpu = (Resolve-Path .venv-proto\Scripts\python.exe).Path
$env:TEMP = $env:TMP = $env:TMPDIR = (Resolve-Path .venv-proto\tmp).Path
$env:TORCH_HOME = (Resolve-Path .venv-proto\torch-cache).Path
& $cpu -I -B prototypes\flat_cpu.py
& $cpu -I -B -m pytest -q -rs -p no:cacheprovider tests/integration/test_proto_flat_cpu.py
```

Переменные действуют в текущем сеансе PowerShell. При подготовке другого окружения установите CPU wheel `torch==2.16.0+cpu` из индекса `https://download.pytorch.org/whl/cpu`, затем проект с группами `prototype,dev`. Базовая установка проекта обходится без torch. Проверки входов требуют NumPy. Без torch четыре вычислительных теста пропускаются.

- Вершины пронумерованы от 0 до 3. Строки Q означают отправление, столбцы — назначение. После 16 элементов Q в порядке строк идут шесть четвёрок (t₀, c, α, β) в порядке дуг 0→1, 1→0, 1→2, 2→1, 2→3, 3→2. Смысл индексов фиксирован. При перестановке записей переносите вместе с ними edge_id, концы, BPR и при наличии цель. Иная топология отклоняется.
- Делители Q и дорожных полей равны 1000 и (10, 1000, 1, 4). Они заданы заранее. Изменение BPR меняет соответствующие элементы входа даже при неизменной Q. Цели и диагностика хранятся отдельно. Вызов `predict(model, batch([inputs]))` не требует решения задачи равновесия.
- При seed 42 сеть 40 → 16 → 6 выдаёт неотрицательную загрузку через Softplus. Умножение на исходные ёмкости и восстановление порядка дуг происходят до MSE. В JSON выводятся ошибка до шага Adam, нормы градиентов, изменение весов и физические потоки после шага. Это проверка вычислений. Для оценки качества потребуется отдельный эксперимент.

## PROTO-001.2 и PROTO-001.3. Графовые пробы на CPU

[Задание](docs/tasks/PROTO-001.2-3.md) · [Edge и MPNN](prototypes/graph_cpu.py) · [HetGAT и KAN](prototypes/hetgat_cpu.py). Выполните в том же окружении из корня проекта. Скрипты используют искусственные данные и печатают JSON. Нужны NumPy и CPU PyTorch. PyG не требуется.

```powershell
$cpu = (Resolve-Path .venv-proto\Scripts\python.exe).Path
& $cpu -I -B prototypes\graph_cpu.py
& $cpu -I -B prototypes\hetgat_cpu.py
& $cpu -I -B -m pytest -q -rs -p no:cacheprovider tests/integration/test_proto_graph_cpu.py tests/integration/test_proto_hetgat_cpu.py
```

**Дорожный граф.** Для цепочек из четырёх и трёх вершин границы узлов равны (0, 4, 7), дуг — (0, 6, 10). Профиль BPR сверяется по ID и концам. Декодер получает состояния двух концов, t₀/10 и c/1000. Параметры α и β проверяются, но в признаках этой пробы не используются. Состояние узла формируется из координат и сумм отправлений и прибытий, делённых на 1000. На двух сценариях цепочки эти суммы одинаковы при разных эталонных потоках. Для Edge обмена нет. В MPNN сообщение по i → j входит в сумму в j. Физический прогноз получается из загрузки и исходной ёмкости после Softplus, затем возвращается к порядку входных дуг каждого образца.

**Гетерограф.** Вариант A использует строку Q/1000 и координаты. B добавляет Qᵢⱼ/1000 к OD-связи. Для обоих нужен согласованный порядок назначений. C берёт те же узловые поля, что и Edge, и явный объём пары, поэтому допускает разные N. Отношения road и od разделены. Пары выбираются по Qᵢⱼ > 0 до масштабирования.

В каждом из двух блоков V и R вершина i читает j по связи i → j. Свойства дороги остаются у исходной дуги. К скалярному произведению проекций добавляется обучаемая поправка по паре или дороге. Нормировка внимания выполняется по соседям каждого читателя. В B и C перед суммированием значение соседа умножается на объём данной пары. При равномерном внимании контроль на цепочке даёт 0,55 и 0,95. Если соседей нет, состояние сохраняется. Упрощения по отношению к исследовательским архитектурам включают одну голову, один V и один R с остаточными связями, LayerNorm и FFN. Точное воспроизведение статьи не проверялось.

**Замена декодера.** На одном входе из 18 чисел вместо MLP ставится один слой KAN. Выход — Softplus от суммы 18 обучаемых одномерных квадратичных B-сплайнов. На фиксированной сетке от −4 до 4 с шагом 1 используются 10 коэффициентов на вход. Вне интервала продолжается значение ближайшего конца, градиент по входу снаружи нулевой. Веса и сетка сохраняются в памяти через state_dict, затем загружаются в новый экземпляр той же конфигурации.

Проверки пригодны для переноса в будущие адаптеры и модели. Они охватывают индексы и границы, разворот результата, различимость OD, изоляцию графов, градиенты и воспроизведение прогноза. Значения MSE до единственного шага Adam не служат сравнением качества моделей.

## DATA-003/004, MODEL-001/002 и TRAIN-001. Обучение Flat MLP

[ТЗ](docs/tasks/DATA-003-TRAIN-001.md) · [критерии обучения](docs/specifications/model-evaluation.md). Рабочие компоненты находятся в устанавливаемом пакете. Для этого примера нужны группы `generation` и `prototype`. В подготовленной `.venv-proto` используется CPU wheel torch 2.16.0+cpu. Для запуска из PowerShell можно использовать те же переменные временных каталогов, что в PROTO-001.1, и сохранить пример в скрипте для `& $cpu -I -B`.

### Пример с одноразовой публикацией

Пример создаёт собственный временный проект с восемью SMP на цепочке из трёх вершин. Каталог с данными и обученными весами удаляется при выходе из контекста. Для существующего совместимого проекта начните с `split = project.splits.load(split_id)` и укажите новый каталог для сохранения результата.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
from transport_equilibrium import Project
from transport_equilibrium.datasets import DatasetSpec
from transport_equilibrium.generation import BprSpec, GraphSpec
from transport_equilibrium.generation.demand import DemandSpec
from transport_equilibrium.generation.series import GenerationRecipe, DemandGroup, GraphGroup
from transport_equilibrium.models import MLPArchitecture
from transport_equilibrium.pipelines import inspect_model, prepare_model, load_model
from transport_equilibrium.splitting import SplitSpec
from transport_equilibrium.training import LossWeights, Trainer

with TemporaryDirectory() as temp:
    root = Path(temp)
    config = root / "configs/project/default.json"
    config.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    config.write_text(json.dumps(dict(schema_version=1, paths={k: k for k in names})), encoding="utf-8")
    project = Project.open(root)
    project.registry.initialize(project_name="flat-demo")
    recipe = GenerationRecipe(
        (GraphGroup(GraphSpec("grid", rows=1, cols=3)),),
        (BprSpec(capacity=60., symmetric=False),),
        tuple(DemandGroup(DemandSpec("uniform", 10*i, active_pairs=int(i != 0))) for i in range(8)),
        seed=42, block_size=3)
    run = project.generation.start(recipe, request_key="gen").run_id
    ids = project.generation.resume(run).sample_ids
    ds = project.datasets.publish(
        project.datasets.preview(DatasetSpec("samples", sample_ids=ids)), request_key="ds")
    candidate = project.splits.preview(SplitSpec(
        "flat", ds.dataset_id, "random_problem", 42, counts=dict(train=4, val=2, test=2)))
    result = project.splits.publish(candidate, audit=project.splits.audit(candidate), request_key="spl")
    split = project.splits.load(result.split_id)
    arch = MLPArchitecture()
    scheme = arch.create_scheme(hidden_dims=(32, 16), include_bpr=True)
    report = inspect_model(split=split, architecture=arch, scheme=scheme)
    print(split, report.status, report.require())
    pipeline = prepare_model(split=split, architecture=arch, scheme=scheme,
                             batch_size=3, seed=42, shuffle_seed=7, preprocessing="standardize")
    trained = Trainer(epochs=3, learning_rate=.01, weights=LossWeights(1, 8, .3)).fit(pipeline)
    print(trained.best_epoch, [r.val.mae_smp for r in trained.history])
    folder = trained.save(root / "model")
    model = load_model(folder, expected_hash=trained.predictor.model_hash)
    network = split.train[0].network
    q = np.zeros((3, 3))
    q[0, 2] = 15
    prediction = model.predict(network, q)
    np.testing.assert_array_equal(prediction, trained.predictor.predict(network, q))
    print("road_flow", prediction)
```

### Проверка совместимости и батчи

- `inspect_model` проверяет метаданные train, val и test. Статус `UNVERIFIED` при `report.ok` оставляет проверку физических массивов до чтения. При `INCOMPATIBLE` см. `report.issues` с разделом, SMP, причиной и сравниваемыми значениями. Состав SPL не меняется.
- Схема Flat v1 требует одинаковой индексированной топологии и канонического порядка дуг генератора. Ширина входа N² + 4E. После строк Q идут четвёрки t₀, c, α, β по edge_id. При `include_bpr=False` ширина N² и требуется единый network_hash. Архитектура поддерживает `silu` и `relu`.
- Параметр `adapter=AUTO` разрешается при подготовке. Явная реализация протокола `Adapter` должна воспроизводить формат `flat-v1`, DataSpec, статистические строки и физические поля стандартного адаптера. Для неё выполняется дополнительная сверка при каждой упаковке. При восстановлении используется известная реализация сохранённого формата. Код пользовательского адаптера в комплект не входит.
- `prepare_model` проходит train в порядке индекса и сверяет реальные оси, параметры дорог и спрос. Вариант `standardize` использует потоковую оценку среднего и стандартного отклонения генеральной совокупности. Для постоянных полей делитель 1. Вариант `identity` сохраняет исходные значения. Физические ёмкости и балансы всегда остаются в исходных единицах.
- `split.train.read_positions([2, 0])` принимает неповторяющиеся неотрицательные локальные индексы типа int, сохраняет порядок, проверяет привязки до и после чтения. Пустой запрос возвращает пустой кортеж. Чтение физических данных сгруппировано по G, NET и BLK. `pipeline.data.batches("train", epoch=0)` перемешивает только позиции, в памяти хранится перестановка O(K) и данные текущей порции. Порядок val/test фиксирован. Пропусков остатка нет.

### Обучение и восстановление

MLP получает только признаковую матрицу, физические ёмкости и маску активного спроса. После Softplus загрузка умножается на c один раз. При нулевой Q возвращается нулевой поток для всех дуг этого SMP. Внутренний батч содержит объединённый вектор дуг. В одиночном прогнозе выход имеет форму [E] и единицы авто/ч.

Trainer использует Adam и заданное число эпох с нумерацией от нуля. Слагаемые потерь — MSE потоков, средняя абсолютная ошибка загрузки и средняя абсолютная невязка баланса. Сначала считается среднее внутри каждого SMP, затем между SMP с равными весами. Выбор лучшей эпохи выполняется по минимальной MAE_smp на всей validation, при равенстве сохраняется более ранняя. Обучение не запрашивает физические массивы test.

Сохранение создаёт новый каталог. Файлы `model.json`, `weights.f64` и `model.sha256` содержат декларативное описание, веса little-endian float64 и контрольную сумму описания, которое включает SHA-256 весов. Предел JSON 64 МиБ. Повторная запись в существующий каталог запрещена. После обрыва выберите новый путь. Для контроля происхождения храните `trained.predictor.model_hash` отдельно и передавайте его в `load_model`. Локальные контрольные суммы сами по себе не подтверждают автора.

Для прогноза в новом процессе достаточно `load_model(folder, expected_hash=known_hash)` и `model.predict(network, demand)`. Можно передать `model.predict_inputs(SampleInputs(graph, profile, demand))`, где `SampleInputs` импортируется из `transport_equilibrium.dataloading`. Комплект предназначен для вывода. Состояние оптимизатора для продолжения обучения и регистрация модели в проектной БД в этот этап не входят.

## MODEL-003/004. Обучение графовых моделей

Пример продолжает скрипт Flat в том же временном каталоге. Внутри `with TemporaryDirectory()` оставьте код до `split = project.splits.load(result.split_id)` включительно и далее подставьте этот фрагмент с тем же отступом. Для проверки разных размеров используйте в рецепте `tuple(GraphGroup(GraphSpec("grid", rows=1, cols=n)) for n in (3, 4))`, шесть величин спроса через `range(6)` и `counts=dict(train=7, val=3, test=2)` в SplitSpec.

```python
from transport_equilibrium.models import EdgeArchitecture, MPNNArchitecture, HetGATArchitecture
from transport_equilibrium.pipelines import prepare_model, load_model
from transport_equilibrium.training import Trainer
from transport_equilibrium.evaluation import evaluate

arch = HetGATArchitecture()
scheme = arch.create_scheme(
    variant="C", hidden_dim=8, all_bpr=True,
    virtual_score="add", road_score="multiply",
    od_use="both", order="VR", decoder="kan",
)
pipeline = prepare_model(split=split, architecture=arch, scheme=scheme,
                         batch_size=4, seed=42, shuffle_seed=7)
result = Trainer(epochs=2, learning_rate=.001).fit(pipeline)
folder = result.save(root / "hetgat-c")
model = load_model(folder, expected_hash=result.predictor.model_hash)
report = evaluate(model, split, partition="val", batch_size=2)
print(report.summary)
report.save(root / "validation.json")
```

**Дорожные модели.** Для Edge или MPNN замените выбор архитектуры на `arch = EdgeArchitecture()` или `arch = MPNNArchitecture()` и создайте `scheme = arch.create_scheme(hidden_dim=8, all_bpr=True)`. Edge декодирует дугу по двум концам и её параметрам. MPNN предварительно суммирует входящие сообщения в узле назначения за один шаг. Обе модели принимают разные N и E. Координаты и суммы отправлений и прибытий оставляют неразличимыми разные матрицы Q с одинаковыми суммами строк и столбцов.

**Входы и выходы.** Графовые адаптеры используют фиксированные шкалы без центрирования и `preprocessing="identity"`. Спрос и ёмкости делятся на 1000, t₀ на 10, β на 4. Координаты и α сохраняются. По умолчанию видны лишь t₀ и c, поэтому для меняющихся α и β включите `all_bpr=True`. Маска положительного спроса строится в исходных единицах. Границы узлов, дорог и OD учитываются раздельно. Декодер переводит загрузку в авто/ч умножением на физическую ёмкость каждой дуги. Нулевой спрос обнуляет весь прогноз соответствующего SMP. Порядок задаётся локальным `edge_id`, нарушение привязки дуг вызывает ошибку.

**HetGAT.** Варианты A и B получают строку Q и координаты, им нужна одна индексированная топология. В A виртуальная связь задаётся положительностью Qᵢⱼ, в B виден и сам объём. В C к координатам и суммам добавлено отдельное отношение с объёмами, размеры сети могут меняться. Для B и C параметр `od_use` выбирает учёт объёма в модификаторе балла (`"modifier"`), умножение Value назначения на Qᵢⱼ/1000 (`"value"`) или оба способа (`"both"`). Для A оставьте `od_use=None`.

Здесь один виртуальный блок V и один дорожный R с одной головой внимания. В каждом блоке на связи i→j узел i читает j. Балл Q/K корректируется по паре или дороге до softmax по соседям читателя. `virtual_score` и `road_score` независимо выбирают пробное сложение (`"add"`) или умножение (`"multiply"`). После агрегации применяются остаточные связи, нормализация и FFN. При пустой окрестности узел сохраняет состояние. Это минимальная реализация для проверки механизмов. Порядок важен. В контрольной цепочке 0–1–2–3 источники 0 и 3 отправляют по 1000 авто/ч к узлам 1 и 2. При переходе от 100 к 900 авто/ч на парах 0→2 и 3→1 объёмы на 0→1 и 3→2 уменьшаются с 900 до 100. Суммы и маски остаются прежними. В этом примере порядок `"VR"` по умолчанию позволяет передать изменение спроса к дуге 1→2. В `"RV"` для C одного прохода каждого типа недостаточно для этой передачи.

**Декодер HetGAT.** На одинаковых признаках дороги и её концов доступны `decoder="mlp"` и `decoder="kan"`. В KAN на каждый вход приходится 10 обучаемых коэффициентов квадратичного B-сплайна на фиксированной сетке от −4 до 4 с шагом 1. За её пределами значение постоянно, производная по входу нулевая. Сетка сохраняется с весами. Модель открывается по зарегистрированному формату, схеме и проверенному описанию входов.

## MET-001 и EVAL-001. Ошибка и допустимость

Функции из `transport_equilibrium.metrics` работают без torch. `flow_errors(reference, prediction, capacity)` вычисляет ошибку в физическом порядке дуг, включая MAE загрузки. `aggregate_errors(records)` возвращает среднее MAE и RMSE отдельных SMP (суффикс `_smp`) и общие MAE и RMSE по всем дугам (`_edge`). В первом случае у каждого образца одинаковый вес.

`physical_metrics(graph, profile, demand, prediction, by_source=None)` проверяет знак и узловую невязку «исходящий минус входящий поток минус чистое отправление» с допуском `balance_atol + balance_rtol * q` (по умолчанию 1e−8 и 1e−10). Отрицательный поток и ненулевая циркуляция при нулевом спросе получают `violated`. При положительном спросе и выполненных необходимых условиях без проверенного свидетельства по источникам статус остаётся `unknown`. Для вычисления относительного разрыва нужен допустимый `by_source` размера N×E и положительный спрос. При Q=0 и нулевом потоке статус `confirmed`, разрыв не определён. Причина отсутствия числа указана в `gap_reason`. Текущие модели предсказывают агрегированный поток, поэтому нулевое покрытие разрыва ожидаемо.

`evaluate(model, split)` по умолчанию проверяет весь val и сопоставляет MAE по SMP с выбранной эпохой. Для test после фиксации процедуры явно нужны `partition="test", allow_test=True`. Исполнитель заново строит зарегистрированные модель и адаптер, сверяет источник, схему, модули, обработчики, веса и буферы до и после расчёта. Используются CPU, float64, eval и отключённые градиенты. Для каждой порции проверяются ID, хеши входа и решения и порядок дуг. В памяти остаются две модели, текущая порция, метаданные раздела и результаты с узловыми невязками.

У отчёта доступны `.summary`, `.samples`, `.to_dict()` и `.save(path)` в строгий JSON только по новому пути. В `seconds` поле `forward` измеряет вызовы модели, `metrics` включает проверки выходов и хеширование прогнозов. `preparation_and_checks` содержит остальное время, включая чтение и проверки входа. `total` начинается после импортов и заканчивается перед сериализацией. Эти времена пригодны для диагностики, сравнение скорости с решателем требует отдельной постановки.

## DATA-002.1. Предварительная проверка разбиения DS

Метод `project.splits.analyze(spec)` показывает, какие задачи придётся оставить вместе и какие ограничения заведомо несовместимы. Он читает опубликованный DS через `load(verify="standard")` и один проход `iter_metadata()`. Состояние реестра проверяется также до и после этого прохода. Архив транспортных файлов не нужен. Назначения train, val, test и объект SPL на этом этапе не создаются.

Пример для опубликованной выше выборки `mixed_12` из 12 задач трёх семейств. Для другого состава скорректируйте точные размеры или задайте доли.

```python
import json
from transport_equilibrium.splitting import SplitSpec

spec = SplitSpec(
    name="Новые задачи",
    dataset_id=result.dataset_id,
    strategy="random_problem",
    seed=42,
    counts={"train": 8, "val": 2, "test": 2},
)
analysis = project.splits.analyze(spec)
print(analysis.status, analysis.sample_count, analysis.group_count, analysis.largest_group)
print(analysis.bounds)
text = json.dumps(analysis.to_dict(), ensure_ascii=False, allow_nan=False)
```

У `mixed_12` семейство графа меняется. Следующий запрос требует постоянства семейства и вернёт `infeasible` с причиной `FIXED_FACTOR_MISMATCH`.

```python
conflict = SplitSpec(
    name="Одно семейство",
    dataset_id=result.dataset_id,
    strategy="random_problem",
    seed=42,
    fixed_factors=("family",),
    counts={"train": 8, "val": 2, "test": 2},
)
negative = project.splits.analyze(conflict)
print(negative.status, negative.reason_code)
for issue in negative.issues:
    print(issue.code, issue.factor, issue.expected, issue.actual)
```

- `precheck_passed` означает, что проверенные необходимые условия выполнены. Существование допустимого распределения ещё не доказано. `infeasible` означает доказанное противоречие. Неверные параметры и повреждённые источники вызывают исключения.
- Во всех стратегиях совпадение `sample_hash` или `problem_hash` удерживает задачи вместе. Один непустой `pair_id` связывает стороны и варианты BPR. Для разрешения пересечений пар одновременно укажите `keep_pairs=False`, `allow_pair_overlap=True` и явное обоснование в `experiment_purpose`.
- `random_problem` использует общие правила. `unseen_demand` связывает одинаковый спрос, `unseen_network` связывает варианты одной сети и по умолчанию одинаковый спрос. Только для `unseen_network` можно задать `allow_demand_overlap=True`. Правило пар продолжает действовать. `unseen_topology` опирается на индексированную топологию, без проверки изоморфизма.
- Группы учитывают транзитивные связи. Их метки — минимальные SMP. Порядок участников следует индексу DS. Обязательный `seed` от 0 до 2⁶⁴−1 сохраняется для последующего распределения и не меняет группы.
- По умолчанию доли составляют 70%, 15%, 15% с допуском 1 п. п. При `counts` допуск нулевой. Для `stratify_by` доступны независимые оси `family`, `scenario`, `pattern`, `regime`. Если нижняя граница доли категории равна нулю или ниже, её присутствие во всех разделах не требуется.
- В `to_dict()` десятичные значения `fractions`, `size_tolerance_pp` и `allocation_tolerance_pp` представлены строками, например `"0.7"` и `"1"`. Так сохраняется точность исходных параметров. На входе используйте числовые значения, для точных десятичных дробей подходит `decimal.Decimal`. Наблюдаемые доли в `statistics["shares"]` записаны числами, исходные счётчики доступны в `statistics["category_counts"]`.

Подробнее см. [контракт разбиения](docs/specifications/splitting.md).

## DATA-002.2.1. Оценка заданного распределения

Внутренний класс `splitting.allocation.AllocationState` принимает результат `analyze` со статусом `precheck_passed`. Он сохраняет исходный анализ и работает в памяти. При `infeasible` исключение `InfeasibleAnalysisError` сохраняет анализ и его `issues`. Противоречивый вход вызывает `InvalidAnalysisError`.

Группу задают её `min_sample_id` типа `ObjectId`. Метод `assign` назначает свободную группу, `move` переносит назначенную в другой раздел, `swap` одновременно меняет местами группы из разных разделов. Методы с префиксом `trial_` дают прогноз без изменения состояния. При применении шаг рассчитывается заново. Ошибка действия вызывает `AllocationError`. Нарушение квоты отражается в оценке и допускает последующее исправление.

`snapshot()` сохраняет независимый снимок назначений и оценки. В `evaluate()` доступны свободный остаток, размеры, квоты и причины нарушений. `upper` задаёт верхнюю границу размера, `effective_upper` учитывает минимумы других разделов. Категории проверяются по каждой выбранной оси отдельно. В пустом разделе доля категории и её отклонение равны `None`. Для полного назначения с тремя непустыми разделами `j` равна сумме `j_size` и слагаемых `j_by_axis` даже при нарушениях. Расчёты используют точные дроби. Допустимость конкретного назначения показывает `feasible`. Выбор действий остаётся за вызывающим кодом. Публикация на этом этапе отсутствует.

## DATA-002.2.2.1. Первоначальное распределение групп

Внутренняя функция `splitting.construction.construct(analysis, *, attempt=0)` выполняет один проход `grouped_greedy_v1` в памяти. Входом служит успешный результат `analyze`. Номер попытки от 0 до 2⁶³−1 входит в адреса локальных потоков `priority` и `construction`. При фиксированных анализе, версии и номере попытки порядок воспроизводится.

В результате `snapshot.assignments` связывает метки целых групп с разделами. `snapshot.score.complete` означает, что все группы назначены. Соблюдение размеров, непустоты и категориальных квот показывает `snapshot.score.feasible`. Предварительная оценка D помогает выбрать очередной раздел. Итоговая J вычисляется по фактическим долям в непустых разделах.

- `general` рассматривает три варианта на группу. Если все три отсечены, проход сохраняет причины и выбирает вариант с наименьшими нарушениями по приоритетам алгоритма. `deadlocks` учитывает все такие шаги, `deadlock_examples` содержит первые 20. Даже без тупиков итоговые квоты могут нарушаться.
- `equal_size` при равных размерах без стратификации минимизирует ошибку размеров среди допустимых целочисленных распределений. `increment_probes` считает рассмотренные приращения, `probes` относится только к пробам общего прохода.
- `equal_size_fallback` сохраняет в `equal_size_evidence` несовместимые интервалы количества групп и завершает общее построение для диагностики.

Неудача общего прохода не доказывает невозможность распределения. Автоматического исправления, повторов и публикации на этом этапе нет.

## DATA-002.2.2.2 — DATA-002.3. Поиск, предпросмотр и аудит

После `analyze` для того же `spec` можно запросить распределение. Оба метода работают на чтение, используют опубликованный индекс DS и метаданные. Физические G, NET, OD и HDF5 не требуются.

```python
candidate = project.splits.preview(spec)
print(candidate.summary())
if candidate.status == "candidate_found":
    print(candidate.partitions["val"])
    if "regime" in spec.stratify_by:
        print(candidate.distribution("regime"))
    checked = project.splits.audit(candidate)
    print(checked.summary())
    print(checked.intersections["problem_hash"])
    print(checked.distributions["val"]["regime_pattern"])
else:
    for issue in candidate.issues:
        print(issue.code, issue.message)
```

- `candidate_found` даёт три непустых раздела с соблюдением ограничений. Порядок SMP соответствует индексу DS. `labels` содержит метку группы для каждой позиции индекса. `assignments` связывает метки с разделами.
- `infeasible` означает доказанное противоречие. При `no_candidate_found` ограниченный поиск завершился без решения. В обоих случаях списки назначений отсутствуют. Диагностическая `score` может показывать лучшие достигнутые отклонения.
- `candidate.can_publish` всегда равен `False`. Аудит заново читает источник и проверяет кандидата независимо от построения. Статус `passed` подтверждает конкретное распределение на момент проверки. `failed` означает обнаруженное нарушение, `blocked` означает отсутствие готового кандидата. Ошибки чтения прерывают вызов. Перед резервированием SPL сервис повторно проверяет аудит и актуальность источника.
- В `checked.intersections` матрицы содержат количества уникальных ключей на диагоналях и общих ключей вне диагоналей. Поле `forbidden` указывает, запрещено ли совпадение. Доля ненулевых OD недоступна, `od_density` равна `None`.
- `to_dict()` даёт независимое представление для строгого JSON. Дроби имеют вид `["числитель", "знаменатель"]`. В этом представлении seed — десятичная строка. В самом `SplitSpec` seed остаётся целым числом. Подробности приведены в [контракте поиска и идентичности](docs/specifications/split-search.md).

## DATA-002.4. Публикация SPL и восстановление

Для публикации нужен актуальный реестр и положительный аудит текущего DS. Сохраните ключ запроса до первого вызова. Внутри того же временного проекта можно продолжить пример с `candidate` из предыдущего раздела.

```python
from contextlib import closing

checked = project.splits.audit(candidate)
if checked.can_publish:
    published_split = project.splits.publish(
        candidate, audit=checked, request_key="split-mixed-12-v1"
    )
    print(published_split.split_id, published_split.reused)
    loaded = project.splits.load(published_split.split_id)
    print(loaded.train, loaded.val, loaded.test)
    with closing(loaded.train.iter_batches(batch_size=4)) as batches:
        print(len(next(batches)))
else:
    print(checked.summary())
```

Повтор с тем же ключом и содержимым вернёт исходный SPL. Для изменённого кандидата выберите новый ключ. После прерывания откройте тот же проект и выполните `project.splits.recover(request_key="split-mixed-12-v1")`. План хранит точные назначения до атомарной регистрации. Восстановление не повторяет поиск и не перезаписывает конфликтующий каталог.

В `data/splits/SPL-XXXX/` находятся манифест, постановка, аудит и три массива с номерами SMP. Образцы остаются в архиве генерации. До резерва проверяется общий размер двух документов плана и чисел SMP. Предел равен меньшему из 64 МиБ и лимита SQLite на длину записи за вычетом 128 байт. Формат, хеши и фазы описаны в [§ 6–7](docs/specifications/splitting.md).

## DATA-002.5. Разделы, экспорт и Jupyter

`project.splits.load("SPL-0001")` сверяет реестр, файлы и актуальность DS. Подставьте ID опубликованного SPL. Разделы `train`, `val`, `test` возвращают `DatasetView`. Поле `positions` хранит позиции в исходном DS, `sample_ids` — соответствующие SMP. Метаданные доступны через `iter_metadata(batch_size=1000)` без физических массивов. Для чтения образцов используйте индекс внутри раздела, `load_sample(sample_id)`, `iter_samples()` или `iter_batches(batch_size=32)`. Чужой SMP вызывает `LookupError`.

1. Откройте [03_split_builder](notebooks/02_data_preparation/03_split_builder.ipynb). Задайте `ROOT`, `DATASET_ID`, стратегию, seed и ограничения. Для передачи в другое ядро включите `EXPORT=True` и укажите новый `ATTEMPT_KEY`.
2. В [04_split_audit](notebooks/02_data_preparation/04_split_audit.ipynb) задайте тот же корень и ключ попытки. Проверьте таблицы и причины отказа. Для публикации явно задайте `PUBLISH=True` и `REQUEST_KEY`.
3. Для чтения укажите `SPL_ID`. Даже если такой записи нет, этот режим пропускает построение и публикацию. При `ROOT=None` проект не открывается. На v7 доступны анализ и аудит DS, операции с SPL пропускаются с пояснением. Автоматической миграции нет.

В Python вызов `project.splits.export_attempt(candidate, audit=checked, attempt_key="run_0001", render=False)` создаёт три JSON в новом каталоге `data/work/splitting/run_0001/`. Сохраняются также причины failed и blocked. Повторный ключ запрещён. Вызов `project.splits.load_attempt(attempt_key="run_0001")` возвращает проверенные `preview` и `audit` без поиска. Для `render=True` (значение по умолчанию) нужна опциональная группа `visualization`. Она добавляет Matplotlib для создания `audit.png`. Без неё доступны таблицы и экспорт с `render=False`. Изображение не изменяет опубликованный SPL.

## GEN-006. Чтение опубликованных образцов

[Контракт Sample](docs/specifications/generator-samples.md) описывает связи идентификаторов, порядок дуг, формы массивов и единицы. В JupyterLab сохраните RUN, показанный в `00_quickstart.ipynb`. В новом процессе укажите корень именно того проекта, где создан RUN. При стандартном режиме demo это `cache/generation_demo` внутри проекта. При переопределении каталога используйте путь из ячейки назначения.

```python
from contextlib import closing
from pathlib import Path
from transport_equilibrium import Project

def read_first(project_root, run_id):
    project = Project.open(project_root)
    api = project.generation
    with closing(api.iter_samples(run_ids=[run_id], batch_size=100)) as catalog:
        record = next(catalog, None)
    if record is None:
        print("В серии пока нет опубликованных образцов")
        return None
    sample = api.load_sample(record.sample_id)
    network = api.load_network(sample.network_id)
    graph, bpr = network.graph, network.profile
    assert graph.topology_hash == record.topology_hash
    assert sample.demand.shape == (len(graph.node_id), len(graph.node_id))
    assert sample.equilibrium_flow.shape == (len(graph.edge_id),)
    assert (graph.edge_id == bpr.edge_id).all()
    return record, sample, network

# Из корня проекта подставьте свой RUN и каталог назначения.
# result = read_first(Path("cache/generation_demo").resolve(), "RUN-000001")
```

`api.iter_samples(run_ids=[run_a, run_b])` читает только метаданные опубликованных заданий в порядке RUN и JOB. Для проверки одного образца используйте `load_sample`. Для проверки всех байтов блока один раз на каждый уникальный BLK вызовите `project.publications.get(record.block_id, verify="full")`. Неудачная полная проверка может изменить статус объекта. Каталог удерживает снимок SQLite до завершения или закрытия, поэтому при раннем выходе применяйте `closing`, как в примере. Закрывайте его перед продолжением серии.

### Воспроизведение контрольной серии

Следующий пример создаёт отдельный временный проект и удаляет его по завершении. Два сценария BPR, три графа, два распределения спроса и два уровня общего спроса дают 24 постановки. Для продолжения существующего эксперимента откройте его проект и передайте сохранённый RUN в `resume`. Блок и номер строки могут различаться между запусками.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from transport_equilibrium import Project
from transport_equilibrium.generation.notebook import build_recipe

with TemporaryDirectory() as temp:
    root = Path(temp).resolve()
    cfg = root / "configs/project/default.json"
    cfg.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    cfg.write_text(json.dumps({"schema_version": 1, "paths": {k: k for k in names}}), encoding="utf-8")
    project = Project.open(root)
    recipe = build_recipe("control24", seed=42, block_size=3)
    assert project.generation.preview(recipe).jobs == 24
    project.registry.initialize(project_name="control")
    api = project.generation
    rid = api.start(recipe, request_key="control24").run_id
    api.resume(rid, max_jobs=7)
    api = Project.open(root).generation
    first = api.resume(rid)
    print(first.statuses, first.failures)
    api.retry_failed(rid, max_iterations=3000)
    final = api.resume(rid)
    print(rid, final.published, len(final.attempts), final.retries)
    record, sample, network = read_first(root, rid)
    print(record.sample_id, sample.demand.shape, sample.equilibrium_flow.shape)
```

В контрольной среде после первого прохода опубликованы 23 образца, одна попытка достигла лимита итераций. После повышения лимита получены 24 уникальных образца за 25 попыток. Для проверки воспроизводимости сравнивайте факторы, хеши постановок, решений и образцов, а также сами массивы. Время решения и локальные номера файлов не определяют содержание образца.

В `tests/fixtures/generation/00_quickstart.ipynb` лежит чистый шаблон. Для запуска скопируйте его рядом с остальными пятью ноутбуками в отдельный каталог. Рабочий quickstart может содержать выводы и дополнительные пустые ячейки.

## GEN-004. Генератор в JupyterLab

Откройте PowerShell в проекте. Если окружение уже подготовлено, достаточно двух команд.

```powershell
# Откройте PowerShell в корне клонированного репозитория.
.\.venv\Scripts\python.exe -m jupyterlab
```

Выберите ядро **Python (Transport Equilibrium)**. Если JupyterLab уже установлен без группы генерации, перед запуском выполните `.\.venv\Scripts\python.exe -m pip install -e ".[generation,notebook]"`. Для нового окружения используйте инструкцию в начале README.

| Открыть | Что сделать |
|---|---|
| [00 · Быстрый старт](notebooks/01_generation/00_quickstart.ipynb) | Начните здесь. Проверьте назначение, выполните план и получите первую строку HDF5. |
| [01 · Граф](notebooks/01_generation/01_graph_generation.ipynb) | Сравните топологии и мосты, опубликуйте G или укажите существующий GRAPH_ID. |
| [02 · Дороги](notebooks/01_generation/02_bpr_generation.ipynb) | Сравните BPR на одном графе, получите NET или откройте NETWORK_ID. |
| [03 · Спрос](notebooks/01_generation/03_demand_generation.ipynb) | Задайте рисунок OD, разреженность, утро и вечер. Получите DEM и PAIR в составе серии. |
| [04 · Солвер](notebooks/01_generation/04_equilibrium_solver.ipynb) | Выполните порцию заданий, продолжите RUN или явно повторите отказы по лимиту. |
| [05 · Аудит](notebooks/01_generation/05_generation_audit.ipynb) | По RUN или SMP откройте результаты в новом ядре. Без ID выполняется встроенный пример. |

### Первый опыт

1. Оставьте `MODE = "demo"` в первой ячейке. Выполните ячейки до инициализации через Shift+Enter. Проверьте корень, состояние реестра, план, свободное место и рисунки. Оценка охватывает основные массивы. Нужен также запас для метаданных, временных файлов и повторов.
2. Продолжите выполнение либо выберите **Run → Run All Cells** для полного примера. На шаге запуска сохраните выведенный RUN. Под итоговой таблицей найдите SMP, график загрузки и хеш проверенной строки. При проверке в Windows полный quick в новом ядре занял примерно 4–5 секунд вместе со стартом ядра. Это наблюдение на малом примере. Размер сети и сходимость меняют время работы.
3. Для продолжения после закрытия ядра откройте 00 или 04 с тем же назначением и задайте `RUN_ID` строкой. Параметры нового рецепта не требуются. Ячейка продолжения обрабатывает до `MAX_JOBS` заданий за вызов. При пустом списке SMP проверьте, остались ли задания, ожидает ли блок заполнения и есть ли отказы. Для одного чтения уже опубликованных данных используйте 05 с ID.
4. Для сравнения профилей смените только `PROFILE`. При `Q_VALUES = None` используются уровни профиля. При `REQUEST_KEY = None` ключ образуют профиль и номер опыта. В quick по умолчанию 4 задания, в control24 — 24, в diverse — 27. Квота случайных графов `GRAPH_COUNT` действует в diverse. В quick можно заменить сетку готовым G или задать одну готовую NET. Каждый профиль поддерживает квоты кандидатов спроса.
5. Чтобы создать новую серию, очистите `RUN_ID` и увеличьте `EXPERIMENT` или смените явный `REQUEST_KEY`. Это требуется при изменении рецепта с прежним ключом. Повтор с исходными настройками продолжает тот же RUN. Для отказа iteration_limit оставьте прежний RUN и задайте `RETRY_ITERATIONS = 3000`. Выполните настройки и отдельную ячейку повтора, затем обновите аудит. Допуски сохраняются. По умолчанию повтор отключён.

### Где сохраняются данные

Демонстрация создаёт при явной инициализации отдельный постоянный проект `cache/generation_demo/` с собственным конфигом, маркером UUID, реестром и данными. Каталог cache исключён из Git. **Удаление демо удаляет его серии и образцы.** Чужой каталог и изменённый маркер вызывают отказ. В ноутбуках 01–03 можно установить `PUBLISH = False` для просмотра в памяти.

Режим `MODE = "main"` явно выбирает проект, найденный по конфигурации и pyproject.toml вверх от текущей папки. Убедитесь, что выведенные пути соответствуют нужному проекту. Инициализация нового опыта допускает создание отсутствующего реестра. Автоматического обновления схемы нет. При переданном RUN в отсутствующем проекте продолжение останавливается.

Для отдельного демо задайте перед запуском JupyterLab абсолютный путь к **новому** подкаталогу. Запускайте команды в одной сессии PowerShell. Повторное выполнение первой строки выберет новый каталог. Для продолжения используйте прежний путь. Переменная не влияет на main.

```powershell
$env:TRANSPORT_EQ_DEMO_ROOT = Join-Path ([IO.Path]::GetTempPath()) ("transport-demo-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m jupyterlab
```

### Независимая проверка

Из корня выполните `.\.venv\Scripts\python.exe -I -B -X utf8 tests\integration\check_generation_notebooks.py`. [Проверочный сценарий](tests/integration/check_generation_notebooks.py) запускает новые ядра через nbclient, копирует ноутбуки во временный проект, проверяет повтор, чтение G и NET, продолжение прерванной серии, аудит по SMP и контрольные 24 постановки. Временные каталоги удаляются при выходе. Зарегистрированное ядро transport-equilibrium должно использовать эту же .venv. [Тесты интерфейса](tests/integration/test_notebook_generation.py) входят в pytest и не требуют сервера Jupyter.

## Общая схема проекта

В [ноутбуке 05](notebooks/04_experiments/05_experiment.ipynb) план исполняется в памяти. [Ноутбук 06](notebooks/04_experiments/06_persistent_experiment.ipynb) сохраняет эксперимент и показывает возврат к нему по ID. Ниже представлена общая схема работы в JupyterLab, включая последующее расширение аналитики.

```mermaid
flowchart TD
    J[JupyterLab] --> G[Генерация и солвер]
    G --> D[(Графы, сети, образцы)]
    D --> S[Dataset и Split]
    J --> E[Task и Experiment]
    E --> P[ExperimentPipeline]
    P --> R[Run / ModelPipeline]
    S --> B[DataModule / DataPipeline]
    R -->|Выбранный адаптер и требования| B
    A[Architecture и Scheme] -->|Требования и рекомендация| R
    A --> M[Model]
    B -->|DataSpec| M
    B -->|Батчи| T[Trainer]
    M --> T
    T --> FT[TrainingResult]
    FT --> V[Evaluation]
    FT --> FA[Artifacts]
    V --> FA
    E -->|Постановка и план| FA
    FA --> PS[PublicationService]
    PS --> F[(SCH, MDL, EVL, EXP)]
    PS --> C[(SQLite)]
    P -->|Состояния и выходы| C
    D --> C
    S --> C
    J --> X[Analysis]
    C --> X
    X --> Y[Таблицы, графики и отчёты]
```

**Первая версия** проходит один полный сценарий от сети и образцов до обучения, сохранения и повторного открытия результатов. План исполняется последовательно с проверкой зависимостей. В EXP-003 восстановление начинается с подтверждённых выходов операций. Продолжение с границы эпохи отложено. Отдельный фоновый процесс и интерактивный Research Explorer предусмотрены как расширения.


Проект исследует отображение

\[
F(G, P, D) = x^*,
\]

где `G` — направленная топология сети, `P` — параметры функции времени проезда BPR на её рёбрах, `D` — матрица спроса между узлами, а `x*` — равновесный поток по рёбрам. На первом этапе топология может оставаться фиксированной: тогда сравниваются модели для `F_G(P, D)`. Формат данных заранее допускает несколько топологий. Ниже зафиксированы планируемые программные контуры, контракты данных, разбиений и размещение результатов.

## Общая концепция исследования

**Генератор** публикует графы, сети и проверенные образцы. **Подготовка данных** фиксирует состав датасета и строит одно или несколько проверенных разбиений. **Эксперимент** выбирает разбиение, управляет обучением и оценкой моделей и сохраняет выводы.

Обычный порядок работы: **сгенерировать достаточно данных → задать цель и требования эксперимента → выбрать или сформировать датасет → найти подходящий опубликованный split или построить новый → найти подходящие обученные модели или обучить недостающие → найти готовые тестовые оценки или провести их → сохранить результаты и выводы**. Для получения новых данных при нехватке исходных образцов отдельно запускается генерация. Сплиттер можно использовать самостоятельно через его ноутбуки; эксперимент обращается к тем же программным модулям.

Спецификация эксперимента задаёт смысл проверки, допустимые исходные данные, требования к split, модели и заранее выбранные целевые метрики. Точная спецификация конкретного split остаётся в `data/splits/`: после выбора эксперимент фиксирует `dataset_id`, `split_id` и хеши их состава. Обученная модель и тестовая оценка имеют собственные идентификаторы и могут использоваться в нескольких экспериментах без копирования checkpoint и повторного обучения.

## Программная структура

Проектируемая структура программ и ноутбуков:

```text
notebooks/
  00_project_overview.ipynb
  01_generation/
    00_quickstart.ipynb
    01_graph_generation.ipynb
    02_bpr_generation.ipynb
    03_demand_generation.ipynb
    04_equilibrium_solver.ipynb
    05_generation_audit.ipynb
  02_data_preparation/
    01_dataset_builder.ipynb
    02_dataset_audit.ipynb
    03_split_builder.ipynb
    04_split_audit.ipynb
  03_models/
    01_architecture_explorer.ipynb
    02_scheme_builder.ipynb
    03_training.ipynb
    04_evaluation.ipynb
  04_experiments/
    01_experiment_builder.ipynb
    02_execution_plan.ipynb
    03_execution_monitor.ipynb
    04_experiment_report.ipynb
  05_analysis/
    01_data_explorer.ipynb
    02_model_explorer.ipynb
    03_experiment_explorer.ipynb
    04_comparison.ipynb
    05_visualization.ipynb
    06_statistics.ipynb
  06_research/
src/
  transport_equilibrium/
    project.py
    publication_service.py
    core/
    generation/
      planner.py
      topology/
      bpr/
      demand/
      runner.py
    storage/
    equilibrium/
      solvers/frank_wolfe.py
      worker.py
      validation.py
    datasets/
    splitting/
      specification.py
      candidates.py
      audit.py
      publication.py
    dataloading/
      contracts.py
      compatibility.py
      module.py
      loader.py
      sampler.py
      batching.py
      torch_backend.py
    preprocessing/
      transforms.py
    models/
      base/
        architecture.py
        scheme.py
        output.py
        exceptions.py
      common/
        adapters/
        features/
        graph/
        layers/
      mlp/
      edge/
      gnn/
        mpnn/
        hetgat/
      kan/
      path/
    training/
      losses.py
      trainer.py
    evaluation/
      evaluator.py
    metrics/
      base.py
      regression.py
      physical.py
    experiments/
      planning.py
      execution.py
    pipelines/
      model_pipeline.py
      inference.py
      bundle.py
    registry/
    artifacts/
      references.py
      schemes/
      models/
      evaluations/
      experiments/
    analysis/          # индекс наблюдений одного исполнения
      __init__.py
      records.py
      observations.py
      diagnostics.py
      dataset.py
    results/           # будущие таблицы, графики и отчёты
```

`src/transport_equilibrium/` — пакет с исполняемой логикой. Ноутбуки задают параметры, вызывают функции пакета и показывают ход работы; алгоритмы генерации и поиска равновесия не определяются внутри ноутбуков.

### Контур генерации данных

**Граница ответственности.** Генератор создаёт графы, сети и проверенные образцы. Он может работать до постановки эксперимента. Отбор в Dataset и распределение по Split выполняются отдельно. Действующие сценарии и ограничения описаны в разделах GEN-001–004.

| Этап | Вход и проверка | Результат |
|---|---|---|
| I. Топология (`generation/topology/`) | Параметры графа, связность, геометрия и порядок дуг | Graph в `data/graphs/` |
| II. Дороги (`generation/bpr/`) | Опубликованный граф и параметры BPR, согласованные по дугам и единицам | Network в `data/networks/` |
| III. Спрос (`generation/demand/`) | Совместимые сети, характеристики спроса, размеры матрицы, нулевая диагональ и неотрицательность | Временные OD-матрицы и задания солверу |
| Расчёт и проверка (`equilibrium/`) | Сеть, спрос, настройки точности и результаты диагностики | Проверенные Samples в блоках соответствующей сети |

**Общий порядок работы.** Для каждого этапа можно выбрать уже опубликованные входы. Планировщик (`planner.py`) проверяет запрос (`Request`) и фиксирует план (`Plan`) с вычисленными параметрами, входными ID, seed и пределом попыток. Невыполнимый запрос возвращает причину отказа. Исполнитель (`runner.py`) ведёт состояние запуска (`GenerationRun`), создаёт кандидатов (`Candidate`) и сохраняет результаты независимой проверки (`ValidationReport`). Сервис `publication_service.py` согласует резервирование ID и регистрацию в `registry/` с физической публикацией через `storage/`. Форматы ID определяет `core/`. Возобновление по `run_id` пропускает опубликованные объекты. Повтор отдельного задания не должен менять случайные параметры остальных.

**Топология.** Сначала рассматриваем простые связные неориентированные графы. Задаём количество графов, число узлов N, ориентацию, требование планарности, число соединений или плотность, seed и лимит попыток. Одно соединение даёт две встречные дуги. Для N ≥ 3 минимум равен N−1, максимум равен 3N−6 при требовании планарности и N(N−1)/2 без него. Для N = 2 возможно одно соединение. Проверяем число связей, отсутствие петель и дублей, обратные дуги, сильную связность, координаты и отдельно планарность и пересечения на рисунке.

Реализованы точное число соединений, доля максимума и доля заполнения диапазона от минимума до максимума. Дробные значения округляются до ближайшего целого, половины вверх. При N = 20 для планарного графа 50% максимума дают 27 соединений и 54 дуги. В GEN-001 реализованы сеточные, радиальные, кластерные и случайные графы.

**BPR.** Один граф допускает несколько сетей. Для каждой дуги задаются время свободного проезда, пропускная способность, α и β. Реализованы константы, случайные параметры, классы дорог и локальные сужения. Коррелированные параметры остаются возможным расширением. Для вычисления времени из расстояния и скорости нужен физический масштаб координат.

**OD-спрос.** Раздельно задаются доля активных пар, суммарный спрос Q, пространственный рисунок и распределение весов. При положительной сумме весов возможна нормировка `D = Q · W / sum(W)`. Заданную интенсивность и наблюдаемую загрузку дорог учитываем отдельно. Для сравнения BPR один спрос можно применить на нескольких сетях одного графа при совпадении порядка узлов. Сохраняем общий `demand_id`, сверяем матрицы и рассчитываем отдельное решение для каждой сети. Связанные матрицы утра и вечера получают общий `demand_pair_id`.

**Солвер и аудит.** В GEN-002 реализован метод Франка — Вульфа. Модуль `solvers/frank_wolfe.py` решает одну задачу, `validation.py` проверяет решение. В GEN-003 исполнитель ведёт очередь и публикует блоки проверенных решений. Сохраняем версию метода, допуски, сходимость, число итераций, время, функционал Бекмана, относительный разрыв и невязку баланса. Для применимости разрыва требуется допустимость по OD. В методе Франка — Вульфа её обеспечивают назначения всего спроса по маршрутам и их выпуклые комбинации. Одних неотрицательности и баланса узлов недостаточно. Принятые численные пороги приведены в разделе GEN-002. Повтор расчёта сохраняет исходный спрос. Отказы учитываем по причинам и режимам спроса, чтобы выявлять смещение состава опубликованных данных.

**Работа в JupyterLab.** В `notebooks/01_generation/` доступны быстрый старт и пять самостоятельных ноутбуков для графов, дорог, спроса, запуска солвера и аудита. Из ноутбука исследователь выбирает входы, проверяет план, запускает или возобновляет вычисления и изучает статистику. Алгоритмы остаются в Python-модулях.

### Программный контур разбиения

`03_split_builder.ipynb` задаёт исследовательский вопрос и требования к разбиению: опубликованный датасет, фиксированные и изменяемые факторы, размеры `train`/`val`/`test`, распределения характеристик спроса, правила группировки и допустимые отклонения. Ноутбук сохраняет спецификацию в `data/work/splitting/run_XXXX/`. `04_split_audit.ipynb` запускает построение кандидата по этой спецификации и показывает результат аудита, включая фактические доли, пересечения и причины отказа. Только прошедший аудит кандидат публикуется в `data/splits/`.

| Модуль | Ответственность |
|---|---|
| `splitting/specification.py` | Проверяет требования, фиксирует `dataset_id` и хеш состава датасета. |
| `splitting/candidates.py` | Отбирает и распределяет образцы с учётом квот и групп связанных данных. |
| `splitting/audit.py` | Независимо проверяет кандидата на соответствие спецификации и отсутствие запрещённых пересечений. |
| `splitting/publication.py` | Сохраняет рабочие результаты и публикует прошедший аудит неизменяемый split. |

### Подготовка данных, обучение и оценка моделей

Ниже приведена целевая структура после принятой DATA-002.5. Последовательность разработки и границы MVP определяет [дорожная карта](docs/architecture/project-roadmap.md).

| Пакет | Ответственность |
|---|---|
| `dataloading/` | Читает опубликованный split и связанные `G`, `P`, `D`, `x*`; проверяет ссылки и формирует пакеты данных для моделей. |
| `preprocessing/` | Готовит признаки и целевые значения, обучает параметры преобразований только на `train`, применяет их к остальным разделам и выполняет обратное преобразование предсказаний. |
| `models/` | Определяет семейства моделей, их схемы и правила создания экземпляров; новые архитектуры добавляются без изменения загрузчика и цикла эксперимента. |
| `training/` | Содержит функции потерь и общий цикл обучения: эпохи, оптимизатор, валидацию, выбор checkpoint и историю обучения. |
| `metrics/` | Определяет интерфейс метрики и конкретные метрики ошибки и физических свойств предсказанного потока. |
| `evaluation/` | Получает предсказания в исходных единицах и рассчитывает указанные метрики на выбранном разделе. |
| `experiments/` | Разрешает условия, планирует и исполняет операции в памяти. За постоянную постановку, исполнения и восстановление отвечает `artifacts/experiments/` через `project.experiments`. |
| `pipelines/` | Согласует модель и данные, готовит pipeline, сохраняет автономный комплект и восстанавливает Predictor. |
| `artifacts/` | Обеспечивает общий путь проверки, публикации и загрузки схем, моделей, оценок и постановок. |
| `registry/` и `storage/` | Ведут связи и статусы в SQLite и хранят файлы. Согласованную публикацию обеспечивает PublicationService. |
| [`analysis/`](docs/specifications/analysis-dataset.md) | Связывает позиции плана с узлами, попытками и выходами. [Сводка проверенных результатов](docs/specifications/analysis-summary.md) проектируется отдельно. |
| `results/` · план | Строит таблицы, графики и отчёты на основе результатов анализа. |

#### Архитектуры нейросетей

**Architecture → Scheme → Model** — три уровня описания. Термины ниже приняты внутри проекта. Имена файлов и методов предварительные.

| Уровень | Что определяет | Пример |
|---|---|---|
| Architecture | Семейство сетей, правила соединения компонентов, допустимые гиперпараметры, требования к данным и рекомендация адаптера | MLP с последовательностью полносвязных слоёв |
| Scheme | Неизменяемую конфигурацию семейства со всеми архитектурными настройками, включая значения по умолчанию. Размерности, зависящие от данных, остаются открытыми | Два скрытых слоя 128 и 64, ReLU, dropout 0,1 |
| Model | Созданную по схеме и DataSpec нейросеть с конкретными весами. Модель существует с инициализации и меняет состояние в ходе обучения | MLP 400 → 128 → 64 → 80 при полной OD-матрице 20 × 20 и 80 дугах |

В `models/base/` размещаются Architecture, Scheme и OutputSpec. Общие реализации адаптеров и вычислительных блоков находятся в `models/common/`. Внутри семейства `architecture.py` отвечает за правила построения, `scheme.py` — за конфигурацию, `model.py` — за вычисления. Локальные признаки и слои добавляются по необходимости. Для вычислительной модели достаточно `torch.nn.Module`.

Общий интерфейс охватывает описание параметров, создание и проверку схемы, требования, рекомендуемый адаптер, описание выхода, проверку данных и сборку. [Подробные контракты и сценарий ноутбука](docs/architecture/dataloading-models.md). Для графовых моделей Scheme позволяет независимо выбирать поддерживаемые MLP/KAN-блоки кодировщика, сообщений, обновления состояний и декодера, задавать порядок обмена, агрегацию, ширину и число раундов.

**Один запуск обучения**

1. Исследователь или механизм подбора выбирает схему, split, настройки подготовки, TrainingConfig и seed. Область поиска и сравнение кандидатов по validation относятся к эксперименту.
2. ModelPipeline выбирает адаптер по рекомендации Architecture или проверяет явную замену. DataModule формирует DataSpec с порядком, типами, единицами и осями признаков и целей. Возможность менять N и E зависит от представления и схемы.
3. После проверки совместимости архитектура создаёт модель с заданной инициализацией. Одна схема допускает несколько экземпляров с разными seed и совместимыми DataSpec.
4. Trainer создаёт оптимизатор для параметров экземпляра и выполняет цикл обучения. Оптимизатор, функция потерь, расписание шага, размер батча и остановка относятся к TrainingConfig. Метрики и итоговая оценка определены в отдельных модулях.
5. Вместе с выбранными весами сохраняются снимок схемы, DataSpec, настройки подготовки и обучения, seed и версии кода. В EXP-003 опубликованная SCH хранится под `artifacts/schemes/`. Переносимый комплект модели содержит полную схему.

#### Связь подготовки данных и архитектуры

Для сопоставления моделей исследователь выбирает общий опубликованный SPL и сопоставимые условия подбора. Несовместимость отражается в отчёте. Ни одна модель не переназначает и не отбрасывает образцы.

| Компонент | Ответственность |
|---|---|
| Architecture + Scheme | Определяют обязательные входы и смысл выхода. Рекомендуют адаптер. |
| ModelPipeline | Разрешает AUTO, проверяет фактическую DataSpec и согласованность OutputSpec с требованиями потерь при обучении. |
| Adapter | Интерфейс в `dataloading/contracts.py`. Реализации определяют признаки, кодирование, сборку и соответствие исходным дугам. |
| DataModule | Принимает правила через интерфейс, читает три независимых раздела и организует подготовку без ветвления по названию модели. |
| Model | Получает только объявленные входы. Возвращает `road_flow` по направленным физическим дугам и, если нужно, дополнительные результаты. |

Предварительный `inspect_model` доступен без создания весов и обучения статистик. При `prepare_model` признаки вычисляют из доступных при прогнозе данных, преобразования обучают на train. Диагностика решателя и эталон исключены из входов. Масштаб восстанавливают однократно с сохранением градиента. При восстановлении используют зафиксированный результат AUTO. [Варианты представления спроса и контрольные проверки](docs/architecture/model-families.md).

Общий цикл эпох выполняет `training/trainer.py`. Функция потерь направляет оптимизацию, метрики оценивают качество. Батчи собираются динамически.

В JupyterLab этапы подготовки, обучения и оценки доступны отдельно. Настройки выбираются в ноутбуках, а исполняемая логика и проверки общие для ручного запуска и полного эксперимента.

## Pipeline и восстановление вычислений

| Уровень | Область ответственности |
|---|---|
| DataPipeline в DataModule | Признаки, нормализация, кодирование и сборка батча |
| ModelPipeline | Одна схема и одно разбиение для обучения. Согласует представление, создание модели, обучение и оценку. При отдельном прогнозе использует сохранённое состояние без Trainer и цели |
| ExperimentPipeline | Разворачивает условия исследования в задания, находит совместимые результаты, запускает недостающие шаги и собирает сравнение |

**Постоянный режим EXP-003.** Логика вычислений остаётся в Python. [Постановку и план](docs/specifications/experiment-persistence.md) публикуем до вычислений. Для каждого исполнения реестр хранит узлы, попытки и подтверждённые ссылки на общие результаты. Итоговый снимок исполнения отделён от неизменяемого EXP.

При возобновлении исполнитель проверяет владельца, план, состояние публикаций, точные ID и хеши. Проверенную MDL можно оценить без нового fit. При потере незавершённых весов новая попытка повторяет обучение с исходными seed. Комплект выбранной по val эпохи позволяет выполнять прогнозы. Для продолжения с конкретной эпохи в будущем понадобится отдельный рабочий checkpoint со всеми состояниями обучения.

## Хранение данных

Это проектная спецификация. Формат HDF5 выбран для предварительной схемы. Размер блока и окончательный формат уточним после измерений скорости чтения, записи и потребления памяти.

**Graph → Network → Samples → Dataset → Split**

Деревья показывают предметные файлы. При публикации комплект дополнительно получает `files.manifest.json` по [правилам хранения](docs/architecture/infrastructure.md). Для добавляемых блоков образцов манифесты ведутся отдельно.

| Уровень | Что фиксирует |
|---|---|
| Graph | Топологию и геометрию графа `G-0001`. |
| Network | Сеть `NET-0001` связывает граф с конкретным набором параметров BPR. Изменение параметров создаёт новую сеть. |
| Samples | Каждый образец имеет глобально уникальный `sample_id` и связывает сеть, OD-спрос и проверенное решение. |
| Dataset | `DS-0001` фиксирует отобранные образцы одной или нескольких сетей. Один образец может входить в разные датасеты. |
| Split | `SPL-0001` распределяет образцы одного датасета между обучением, валидацией и тестом. |

Например, из 100 000 образцов сети можно выбрать 5 000 для `DS-0001` и создать два разбиения с разными seed. Оба используют те же массивы. Новые результаты генерации не меняют состав опубликованного датасета.

```text
data/
  graphs/G-0001/
    topology.npz
    nodes.csv
    metadata.json
    visualization.png
  networks/NET-0001/
    bpr.npz
    edges.csv
    metadata.json
    samples/
      block_0001.h5
      block_0002.h5
  datasets/DS-0001/
    specification.json
    sample_ids.npy
    sample_hashes.npy
    statistics.json
    files.manifest.json
  splits/SPL-0001/
    specification.json
    train.npy
    validation.npy
    test.npy
    audit.json
    audit.png
  work/
    generation/
    processing/
    splitting/
    experiments/
registry/
  project.sqlite
```

### `data/work/`: рабочая область

`work/` предназначена для промежуточного состояния. `work/generation/` обслуживает генерацию, `work/splitting/` — попытки разбиения. Для моделей и оценок используются `work/models/`, `work/evaluations/` и `work/test-evaluations/`. Файлы из `work/` не служат источником готовых образцов для обучения.

В единой базе `registry/project.sqlite` ведётся реестр задач солвера. Для каждой задачи он хранит `network_id`, `job_id`, `run_id`, `graph_id`, `bpr_id`, `demand_id`, путь к OD-матрице, параметры и версию солвера, статус, число попыток и диагностическое сообщение. Обработчик выбирает очередную задачу со статусом `pending`; после выполнения она исчезает из списка ожидающих, но её запись остаётся для аудита и безопасного возобновления работы. Предусмотрены состояния `pending → running → solved → validated → published` и `failed` для неудачных расчётов. При прерывании запуска состояние `running` проверяется перед повторной постановкой задачи в очередь.

В `data/work/generation/` планы и промежуточные файлы группируются по этапу и запуску в `graphs/run_XXXX/`, `bpr/run_XXXX/` и `od/run_XXXX/`. Последний хранит временные матрицы спроса и результаты солвера. Один спрос может использоваться для нескольких сетей на одном графе.

После проверки публикуется целый блок образцов. Повтор после сбоя сверяет идентификаторы и хеши уже опубликованного блока и восстанавливает недостающие записи каталога без дублирования образцов.

`work/splitting/run_XXXX/` хранит одну попытку построения разбиения. `specification.json` создаётся до запуска сплиттера; `candidate_assignments.csv` — предварительное распределение образцов, если его удалось построить; `audit.json` — результат проверки, в том числе причины неудачи и сведения о нехватке подходящих данных. При неудаче эти файлы остаются в рабочей области, а каталог в `data/splits/` не создаётся. При успехе спецификация, проверенные назначения и отчёт публикуются вместе. `run_id` обозначает попытку и не равен `split_id`, который относится только к опубликованному разбиению.

Оба пути обучения готовят результат в `data/work/models/<training_id>/`. Исполнение сохраняет незавершённую оценку в `data/work/evaluations/<attempt_id>.json`. Связь с конкретным запуском, владельцем и попыткой записывается в SQLite. У постановки EXP, опубликованных моделей и оценок отдельные неизменяемые пакеты.

Опубликованные графы, параметры сетей и блоки образцов неизменяемы. Новые образцы добавляются отдельными блоками.

### `topology.npz`: топология

Каноническое машинное представление направленных связей. Никаких параметров BPR и потоков здесь нет.

| Массив | Форма и тип | Смысл |
|---|---|---|
| `schema_version` | скаляр, строка | Версия контракта файла; первоначально `1`. |
| `num_nodes` | скаляр, `int64` | Число узлов `N`. |
| `num_edges` | скаляр, `int64` | Число направленных рёбер `E`. |
| `node_id` | `[N]`, `int64` | Устойчивые ID узлов в порядке индексов OD-матрицы; в первой версии `0…N-1`. |
| `edge_id` | `[E]`, `int64` | Устойчивые ID рёбер в порядке индексов целевого потока; в первой версии `0…E-1`. |
| `tail` | `[E]`, `int64` | ID начального узла каждого направленного ребра. |
| `head` | `[E]`, `int64` | ID конечного узла того же ребра. |

Столбец `i` будущего `edge_index` для GNN составляется из `(tail[i], head[i])`. Значение `equilibrium_flow[i]` относится именно к `edge_id[i]`. Порядок рёбер после генерации не меняется. Встречные направления — два отдельных ребра. В первой версии не допускаются петли и повторные направленные пары `(tail, head)`.

### `nodes.csv`: геометрия и узлы

Одна строка на узел; обязательные колонки:

| Колонка | Смысл |
|---|---|
| `node_id` | ID узла, совпадающий с `topology.npz`. |
| `x`, `y` | Постоянные координаты в объявленной для графа системе координат. |

Координаты нужны для воспроизводимого рисунка и, если эксперимент этого требует, могут стать признаками модели. Единицы и система координат записываются в `metadata.json`; нельзя молча считать координаты географическими широтой и долготой. Порядок строк предпочтительно совпадает с `node_id`, но загрузчик обязан сверять ID явно.

### `visualization.png`: изображение сети

Читаемая схема по сохранённым `x,y`, с номерами узлов и стрелками направлений. Она отображает топологию и геометрию, общие для всех BPR-сценариев. Толщину или цвет по потоку здесь не рисуем: поток зависит от образца. PNG — производный артефакт; численные расчёты не должны считывать из него данные.

### `metadata.json`: паспорт графа

Обязательные поля первой версии:

| Поле | Смысл |
|---|---|
| `schema_version`, `graph_id` | Версия формата и идентификатор каталога. |
| `generator` | Название алгоритма, его параметры и seed генерации. |
| `num_nodes`, `num_directed_edges`, `num_undirected_pairs` | Размеры графа. |
| `strongly_connected` | Достижимость любого узла из любого другого с учётом направлений. Для произвольного OD-спроса требуется `true`. |
| `planar_underlying_graph` | Результат проверки планарности графа после удаления направлений. |
| `geometric_crossings` | Число пересечений нарисованных отрезков вне общих концов; это отдельная проверка, не равная абстрактной планарности. |
| `coordinate_system`, `coordinate_unit` | Система и единица координат в `nodes.csv`. |
| `created_at`, `topology_hash` | Время создания и контрольная сумма канонических массивов топологии. |

Для первой серии плоских синтетических дорог генератор может требовать `planar_underlying_graph=true` и `geometric_crossings=0`. Это правило конкретной серии, а не утверждение, что реальные дорожные сети всегда планарны: мосты и тоннели могут нарушать его. Схема записи позволяет впоследствии хранить такие сети отдельно.

### `data/networks/NET-0001/` — транспортная сеть

Паспорт сети связывает `network_id` с парой `(graph_id, bpr_id)`. Несколько сетей могут ссылаться на одну топологию. Порядок рёбер определяется файлом `topology.npz` соответствующего графа.

Время проезда на ребре `i` рассчитывается как

\[
t_i(x_i)=t_{0,i}\left[1+\alpha_i(x_i/c_i)^{\beta_i}\right].
\]

`bpr.npz` — канонический численный файл с `schema_version`, `graph_id`, `bpr_id`, `edge_id` и массивами `[E]` типа `float64`: `free_time` (`t0`), `capacity` (`c`), `alpha`, `beta`. Порядок `edge_id` должен совпадать с `topology.npz`. Значения `free_time` и `capacity` положительны, `alpha` неотрицательны, `beta` не меньше единицы. Единица `free_time`, единица `capacity` и временной горизонт спроса должны быть согласованы и указаны в `metadata.json`.

`edges.csv` — читаемый экспорт тех же величин, одна строка на направленное ребро:

| Колонка | Смысл |
|---|---|
| `edge_id`, `tail`, `head` | ID ребра и его концов, сверяемые с `topology.npz`. |
| `free_time` | Время свободного проезда `t0`. |
| `capacity` | Пропускная способность `c` за установленный период. |
| `alpha`, `beta` | Коэффициенты BPR этого ребра. |

CSV создаётся из NPZ и служит для проверки и экспорта; ручное расхождение файлов считается ошибкой. Дополнительные свойства дороги могут вводиться новыми версиями схемы.

`metadata.json` — паспорт сети: `network_id`, `schema_version`, `graph_id`, `bpr_id`, `graph_topology_hash`, `generator` с параметрами и seed, `time_unit`, `flow_unit`, `demand_period`, сводки (`min`, `median`, `max`) для `free_time`, `capacity`, `alpha`, `beta`, `created_at` и `bpr_hash`. Ссылка на хеш топологии не позволяет случайно присоединить параметры к другому графу.

### Блоки образцов

Один файл `samples/block_0001.h5` содержит M образцов одной сети. Строка i связывает `demand[i]` из массива формы `[M, N, N]`, `equilibrium_flow[i]` из массива формы `[M, E]`, диагностику `solver/` и поля `metadata/`. Атрибуты блока включают версию схемы, идентификаторы сети и блока, хеши топологии и BPR. Общие массивы сети хранятся отдельно.

Для каждого образца сохраняются следующие сведения.

| Колонка | Смысл |
|---|---|
| `graph_id`, `bpr_id`, `sample_id`, `demand_id`, `demand_pair_id` | Идентичность сценария, пары и OD-матрицы; `demand_pair_id` объединяет связанные сценарии «утро/вечер», иначе пуст. |
| `network_id`, `block_id`, `row_index` | Адрес строки в блоке сети. Индексация с нуля. |
| `demand_regime`, `demand_pattern` | Масштаб спроса (`low`, `medium`, `high`, `stress`) и его рисунок (`distributed`, `many_to_few`, `few_to_many` и т. п.). |
| `total_demand`, `active_od_pairs` | Сумма OD-матрицы и число положительных элементов вне диагонали. |
| `max_flow_capacity_ratio` | Максимум `equilibrium_flow / capacity` по рёбрам. |
| `solver_name`, `solver_version`, `solver_tolerance`, `solver_iterations` | Как получена метка. |
| `solver_converged`, `solver_relative_gap`, `max_balance_residual` | Проверка качества метки. |
| `sample_seed`, `sample_hash` | Воспроизводимость и целостность образца. |

Числовые характеристики вычисляются из файлов, а не вводятся вручную. Плотность OD-матрицы задаётся `active_od_pairs / (N(N-1))`; для неё можно хранить дополнительную колонку `od_density`. Режим, пространственный рисунок и плотность — разные оси спроса. Дополнительные признаки вводятся с новой версией схемы. Разбиение на train/val/test сюда **не записывается**: один и тот же неизменяемый набор образцов может участвовать в нескольких версиях разбиения.

### Каталог `registry/project.sqlite`

Первичны опубликованные файлы и их паспорта. SQLite хранит восстанавливаемый индекс графов, сетей, блоков, образцов, датасетов и разбиений. По `sample_id` каталог возвращает сеть, блок и номер строки. Адрес файла состоит из логического корня и относительного пути. Для поиска доступны характеристики графа, режим спроса и качество решения. При восстановлении каталога проверяются ссылки, уникальность ID и хеши. Очередь солвера, статусы и попытки хранятся в этой же базе и требуют резервного копирования.

### Датасеты в `data/datasets/`

[Архитектура DATA-001](docs/specifications/datasets.md) · [Первое задание DATA-001.1](docs/tasks/DATA-001.1.md). Первая подзадача ограничена предварительным отбором из каталога GEN-006. Постоянное хранение ниже описывает следующий этап.


[Хранение и публикация DATA-001.2](docs/specifications/dataset-publication.md) · [Принятая DATA-001.2.1](docs/tasks/DATA-001.2.1.md) · [Публикация DATA-001.2.2](docs/tasks/DATA-001.2.2.md) · [Восстановление DATA-001.2.3](docs/tasks/DATA-001.2.3.md).

Реализованы [открытие DS и чтение метаданных](docs/tasks/DATA-001.3.1.md). По [контракту доступа](docs/specifications/dataset-access.md) реализованы [одиночное чтение и последовательный обход](docs/tasks/DATA-001.3.2.1.md). Доступно [пакетное чтение](docs/tasks/DATA-001.3.2.2.md) через `iter_batches`. По [контракту аудита](docs/specifications/dataset-access.md) реализована [DATA-001.3.3.1](docs/tasks/DATA-001.3.3.1.md). По [DATA-001.3.3.2](docs/tasks/DATA-001.3.3.2.md) реализованы физический аудит `full` и `summary()` для всех трёх уровней. Проверка при `load(verify="full")` сохраняется.

Доступны `project.datasets.preview(spec)`, `project.datasets.publish(preview, request_key=...)` и `project.datasets.recover(request_key=...)`. Внутренние модули уже проверяют снимок, вычисляют четыре отпечатка и восстанавливают тот же состав из пакета или полей плана без повторного отбора.

Формат v1 включает `specification.json`, `sample_ids.npy` (номера SMP, `<i8`), `sample_hashes.npy` (по 32 байта в порядке ID) и `statistics.json`. Хранилище добавляет `files.manifest.json`. План хранит две строки UTF-8 и содержимое массивов без заголовков. Их суммарный предел равен 64 МиБ. При передаче соединения действует также ограничение SQLite с запасом 128 байт для остальных полей строки. Пиковая память на обработку может быть больше размера плана. Проверка отпечатков не заменяет сверку исходных SMP и файлов генератора.

В v7 добавлены `datasets`, `dataset_members` и `dataset_publication_plans`, в v8 — `splits`, `split_members` и `split_publication_plans`. На v6 доступны чтение каталога GEN-006 и предварительный отбор с проверкой структуры и истории. С v7 доступно чтение DS, с v8 — SPL. Полная [матрица совместимости](docs/specifications/sqlite-registry.md#совместимость-чтения) включает и результаты исследований. Для записи нужна текущая схема. Открытие проекта не меняет реестр. Сначала изучите `project.registry.migrations.plan()`. Для перехода сохраните резервную копию проекта и отдельно выполните `project.registry.migrations.apply()`.

Пример независимой проверки на одноразовых проектах из корня с установленными зависимостями генерации и pytest:

```powershell
.venv\Scripts\python.exe -I -B -m pytest -q -rs -p no:cacheprovider tests/unit/test_dataset_package.py tests/integration/test_dataset_migration.py tests/integration/test_dataset_publication.py tests/integration/test_dataset_recovery.py
```

По проекту каждый DS сохраняет параметры отбора, точные пары номеров SMP и хешей, отчёт и статистику. Координатор готовит пакет рядом с целевым каталогом и формирует манифест. До регистрации в SQLite пакет недоступен через каталог Dataset. Восстановление опирается на сохранённый план. Изменение состава требует нового DS.

## Разбиения: `data/splits/`

Ниже приведена исходная концепция. Состав MVP и очередность работ определены в [контракте DATA-002](docs/specifications/splitting.md). В дополнение к ID используются problem_hash и хеши соответствующих факторов. Для утренних и вечерних сценариев поле demand_pair_id в каталоге называется pair_id. Расширенные квоты и признаки подключаются поэтапно.

Для каждого разбиения фиксируются исходный датасет и правила распределения его образцов. Изменение назначений создаёт новый `split_id`.

### `specification.json`: постановка разбиения

Спецификация создаётся **до запуска программы разбиения** в `data/work/splitting/run_XXXX/`; в `data/splits/SPL-XXXX/` она попадает только после успешного аудита. Обязательные поля и их назначение:

| Поле | Смысл |
|---|---|
| `schema_version`, `split_id` | Версия контракта; `split_id` присваивается опубликованному разбиению, в рабочей спецификации ещё отсутствует. |
| `experiment_purpose` | Исследовательский вопрос, например чувствительность к спросу или BPR. |
| `dataset_id`, `dataset_hash` | Идентификатор DS и хеш содержимого с сохранением кратности. Для проверки конкретных номеров SMP использовать также `membership_hash`. |
| `fixed_factors`, `varying_factors` | Явно фиксируемые и изменяемые факторы: топология, BPR, OD-спрос. |
| `partition_sizes` | Требуемое число или доля образцов в `train`, `val`, `test`; единица (`count`/`fraction`) задаётся явно. |
| `regime_distribution` | Целевые доли режимов спроса, одинаковые для всех трёх разделов **по умолчанию**. |
| `partition_overrides` | Необязательное переопределение долей и ограничений отдельно для `train`, `val`, `test`. |
| `other_strata` | Необязательные квоты по рисунку спроса, плотности OD и другим объявленным признакам. |
| `allocation_tolerance_pp` | Допуск в **процентных пунктах** для долей внутри каждого раздела: цель 10% при допуске 1 п. п. означает 9–11%. |
| `grouping_rule`, `overlap_policy` | Какие связанные образцы распределяются вместе и какие пересечения между разделами сознательно допускаются. |
| `seed`, `min_counts`, `label_quality_limits` | Воспроизводимость, минимальные объёмы и допустимое качество solver labels. |

Например, при фиксированных `graph_id` и `bpr_id` меняются OD-матрицы; при фиксированных `graph_id` и `demand_id` меняются BPR-сценарии; при фиксированном `graph_id` могут меняться оба фактора. Доли `demand_regime` — только одна ось; распределение `demand_pattern` и `od_density` настраивается отдельно. Если целевые квоты несовместимы с числом доступных образцов или с правилом группировки, программа сообщает об этом, а не ослабляет условия молча.

### Состав готового разбиения

Файлы `train.npy`, `validation.npy` и `test.npy` содержат только ID образцов. Раздел `val` соответствует `validation.npy`. Массивы не содержат повторов, попарно не пересекаются и вместе покрывают весь датасет.

Правило группировки определяется вопросом исследования. При испытании на **новом спросе** один `(graph_id, demand_id)` остаётся в одном разделе во всех BPR-сценариях; связанные «утро/вечер» по `demand_pair_id` тоже остаются вместе. При испытании на **новом BPR** целый `(graph_id, bpr_id)` находится в одном разделе. Повторение одинакового спроса в разных BPR-разделах допускается только при явно заданном `overlap_policy`: так можно изолировать влияние BPR. Эксперимент «обучение на утре, тестирование на вечере» также требует явно разрешить разделение `demand_pair_id`. Эти пересечения всегда отражаются в аудите.

### `audit.json` и `audit.png`: фактическая проверка

Программа сначала строит **кандидат назначений** в `work/splitting/`, проверяет его и лишь после успешной проверки публикует три массива ID в `splits/`. Рабочий `audit.json` хранит `schema_version`, `run_id`, хеши спецификации и датасета, `status` (`passed`/`failed`), причины отказа и фактические показатели по каждому разделу; после публикации отчёт также содержит `split_id` и хеши трёх массивов. Проверяются уникальность и существование образцов, соответствие хешей, соблюдение `fixed_factors`, группировки и политики пересечений, объёмы выборок, все квоты с допуском и качество меток.

Аудит показывает таблицы `partition × demand_regime × demand_pattern`, распределения суммарного спроса и плотности OD, число BPR-сценариев и графов, а также пересечения `demand_id` и `demand_pair_id` между разделами. Если условия не выполнены, `status=failed`, объяснение сохраняется, а готовый split не выдаётся. `audit.png` визуализирует эти же показатели для чтения человеком; источником чисел остаётся JSON. После публикации split считается неизменяемым. Нормализация обучается только на `train`, подбор — по `val`, итоговая оценка — по `test`.

<a id="experiment-design"></a>

## Проверка комбинаций эксперимента

Эту ячейку можно выполнить в ядре с установленным пакетом без PyTorch. В примере исследователь меняет декодер одной модели на одном разбиении. Идентификатор SPL условный. На этом шаге не нужно открывать Project.

~~~python
from transport_equilibrium.experiments import compile_design

condition = {
    "data": {"split_id": "SPL-0001"},
    "model": {
        "architecture": "hetgat-v1",
        "adapter": "AUTO",
        "scheme": {
            "variant": "C", "order": "VR", "all_bpr": True, "hidden_dim": 16,
            "decoder": {"$vary": {"MLP": "mlp", "KAN": "kan"}},
        },
    },
    "training": {"epochs": 8, "learning_rate": 0.003, "batch_size": 6},
    "evaluation": {"partition": "val"},
}
design = {
    "combinations": {"C1": {"grid": ["model.scheme.decoder"]}},
    "result": "@C1",
}

result = compile_design(condition=condition, design=design)
for case in result.iter_cases(limit=5):
    print(case.to_dict())
result.validate()
print(result.case_count)  # 2
~~~

Декодеры появятся в порядке `KAN`, `MLP`. В `choices` хранится метка варианта, например `{"model.scheme.decoder": "KAN"}`. Значение `"kan"` остаётся в снимке `result.to_dict()`. Поле `group_path` показывает, из какой группы пришёл вариант. Если в условии нет `$vary`, вызов `compile_design(condition=condition)` даёт один вариант.

- `grid` перебирает все пары. `zip` сопоставляет одинаковые ключи групп на каждом уровне. В [примере nested](docs/tasks/EXP-001.1.examples.json) получаются 8 вариантов Flat MLP на S1 и 12 вариантов HetGAT на S2. Для сравнения декодеров при прочих равных используйте пары внутри S2. Между S1 и S2 меняются одновременно модель и разбиение.
- Предпросмотр проверяет только посещённую часть. Вызов `validate()` и свойство `case_count` требуют полной проверки достижимых комбинаций. При ошибке перехватите `DesignError` из того же пакета. Поля `stage` и `reason` описывают этап и причину, при конфликте доступны адрес поля и путь от корня. Для больших несовпадающих `zip` сначала смотрите `str(error)`. Запросы `error.left_only`, `error.right_only` и `error.to_dict()` формируют полные списки различий и могут потребовать много памяти.
- Число вариантов не учитывает повторы. Успешная проверка Design ещё не означает, что выбрано значение каждой активной оси.

Продолжение примера. [Подстановка значений](docs/tasks/EXP-001.2.1.md) возвращает сами параметры и путь, по которому исследователь их выбрал.

~~~python
from transport_equilibrium.experiments import iter_selected_conditions

for item in iter_selected_conditions(result, limit=5):
    row = item.to_dict()
    print(row["origin"]["group_path"], row["condition"]["model"]["scheme"]["decoder"])
~~~

Результат — `['KAN'] kan` и `['MLP'] mlp`. В `origin` остаются адреса с метками, индекс и хеш снимка. В `condition` сохраняются только выбранные ветви и константы. Если забыли выбрать ширину активной модели, получите `DesignError` с этапом `resolve` и адресом поля. Чтобы проверить полноту выбора во всей серии, пройдите итератор до конца без лимита. На этом шаге `AUTO` ещё остаётся строкой.

Чтобы увидеть полные настройки до обращения к проекту, продолжите тот же пример.

~~~python
from transport_equilibrium.experiments import iter_configured_conditions

for item in iter_configured_conditions(result, limit=5):
    record = item.to_dict()
    cfg = record["condition"]
    print(cfg["model"]["adapter"], cfg["model"]["scheme"]["decoder"],
          cfg["preprocessing"], cfg["training"]["loss"])
~~~

Обе схемы получат `heterogeneous-v1` и `identity`. Поля `origin.explicit`, `origin.defaults` и `origin.automatic` показывают, что задал исследователь, что добавили компоненты и как разрешился автоматический выбор. Настройки `evaluation.partition = "test"` требуют отдельного допуска. Эта ячейка не выполняет оценку.

### Проверка опубликованного разбиения

Для дальнейших ячеек нужен открытый `project`. Замените условный `SPL-0001` в исходном Condition идентификатором своей публикации и повторите компиляцию. Затем проверьте все варианты.

~~~python
from transport_equilibrium.experiments import validate_conditions

report = validate_conditions(result, project=project)
print(report.processed, report.successful, report.unique_conditions)
for issue in report.summary["errors"]:
    print(issue)
conditions = report.require()
~~~

Для двух совместимых декодеров ожидается `2 2 2`. Для диагностики одного варианта откройте `report.rows[0].to_dict()`. Если хотя бы одно условие не прошло проверку или был задан `limit`, вызов `require()` остановит переход к повторам. Для больших серий можно последовательно просматривать `iter_condition_checks(result, project=project)` без накопления полного отчёта. Проверка использует метаданные. Статус `UNVERIFIED` оставляет проверки физических массивов исполнителю. Доступ к тестовым ответам закрыт.

### Повторы обучения

Повторы задаются один раз для всех условий. В этом примере каждый декодер получит одинаковую последовательность из трёх пар seed. Чтобы изучить только инициализацию при фиксированном перемешивании, замените конструктор на `Repetitions(pairs=[(42, 7), (43, 7), (44, 7)])`.

~~~python
from transport_equilibrium.experiments import Repetitions, iter_run_specifications

repetitions = Repetitions(count=3, parent_seed=42)
for run in iter_run_specifications(report, repetitions=repetitions):
    print(run.case_index, run.repetition_index, run.model_seed, run.shuffle_seed)
~~~

Получится шесть заданий. Повторные ссылки на задание сохраняют свои пути и имеют общий `run_hash`. При подсчёте разброса считайте их один раз. В Python seed остаются числами. В JSON они записываются десятичными строками, чтобы сохранить все 64 бита.

### Вычислительный план

Используйте полный отчёт проверки и те же повторы. Планировщик повторно сверяет опубликованные данные. Он читает метаданные и индекс Dataset через NumPy. Физические образцы, эталонные потоки и веса при построении плана не нужны.

~~~python
from transport_equilibrium.experiments import build_plan

plan = build_plan(report, project=project, repetitions=repetitions)
plan.validate()
print(plan.summary["counts"])
for binding in plan.bindings:
    print(binding.case_index, binding.repetition_index, binding.train_id, binding.evaluate_id)
~~~

На одном SPL для двух декодеров и трёх повторов получается 21 операция — одна загрузка, две инспекции, шесть подготовок, шесть обучений и шесть оценок. Если изменились только настройки оценки, `train_id` совпадает, а `evaluate_id` различается. Разные публикации SPL никогда не используют одно обучение, даже если состав train и val совпал.

### Выполнение в памяти

[Ноутбук 05](notebooks/04_experiments/05_experiment.ipynb) проводит сравнение HetGAT-C с декодерами MLP и KAN на одном SPL. По умолчанию проект не открывается и обучение отключено. Укажите `ROOT` и `SPL_ID`, сначала просмотрите план, затем установите `EXECUTE = True` и повторите выполнение с начала в ядре TES CPU. Следующая ячейка запускает план из предыдущего примера.

~~~python
from transport_equilibrium.experiments import execute_plan

execution = execute_plan(plan, project=project)
print(execution.summary)
for item in execution.bindings:
    if item.report is not None:
        print(item.binding.case_index, item.binding.repetition_index,
              item.best_epoch, item.report.summary["mae_smp"])
    else:
        print(item.binding.case_index, item.status)
for operation in execution.operations:
    if operation.error:
        print(operation.node_id, operation.error)
~~~

`execution.ok` подтверждает успех всех узлов. `item.history` содержит ход обучения, `item.report.samples` даёт результаты по образцам при успешной оценке. История и отчёты остаются в памяти. Веса освобождаются после разрешённых оценок. Повторный вызов `execute_plan` запускает вычисления заново. Для обучения с экспортом весов используйте [ноутбук 03](notebooks/03_models/03_training.ipynb).

Оценка test получает `WAITING_APPROVAL`. Когда у обучения есть только такой потребитель, оно откладывается. В этой версии нет способа открыть test через эксперименты или продолжить отложенную оценку после закрытия ядра.

### EXP-003.1 · Переносимые ссылки на публикации

Для уже открытого `project` с опубликованным `SPL-0001` можно получить ссылку, передать её через JSON и проверить в другом ядре. При переносе проекта откройте его по новому пути и передайте сохранённую ссылку. UUID проекта должен сохраниться.

~~~python
import json
from transport_equilibrium.artifacts import (
    PublicationRef, capture_reference, verify_reference,
)
from transport_equilibrium.core.identifiers import ObjectType

ref = capture_reference(project, "SPL-0001", expected_type=ObjectType.SPLIT)
saved_json = json.dumps(ref.to_dict())

again = PublicationRef.from_dict(json.loads(saved_json))
checked = verify_reference(project, again, expected_type=ObjectType.SPLIT)
print(checked.object_id, checked.manifest_sha256)
~~~

`from_dict` проверяет форму восьми полей без открытия БД. Получение и проверка ссылки сначала сверяют реестр, затем манифест и все перечисленные файлы пакета, после чего заново читают регистрацию. Данные и статусы остаются неизменными. При отказе `PublicationReferenceError` содержит `object_id`, `stage`, `reason` и `detail`. Проверка полного пакета требует чтения его файлов. Она не обходит зависимые объекты, не открывает физические образцы SPL и не даёт разрешения на test.

[Общая ссылка на публикацию](docs/tasks/EXP-003.1.md) охватывает DS, SPL, SCH, MDL, EVL и EXP. При загрузке каждый сервис также сверяет содержимое пакета с предметными таблицами и источниками.

### EXP-003.2.1 · Переносимое описание Scheme

[Описание схемы](docs/tasks/EXP-003.2.1.md) позволяет передать параметры Flat MLP, Edge, MPNN или HetGAT в другой процесс без проекта, выборки и PyTorch. Используйте штатный экземпляр архитектуры без переопределённых атрибутов и методов.

```python
import json
from transport_equilibrium.artifacts.schemes import SchemeDescriptor, describe_scheme
from transport_equilibrium.models import HetGATArchitecture

arch = HetGATArchitecture()
scheme = arch.create_scheme(variant="C", hidden_dim=32, all_bpr=True, decoder="kan")
descriptor = describe_scheme(arch, scheme)

saved = json.dumps(descriptor.to_dict())
loaded = SchemeDescriptor.from_dict(json.loads(saved))
restored_arch, restored_scheme = loaded.restore()
assert type(restored_arch) is type(arch) and restored_scheme == scheme
assert loaded.scheme_hash == descriptor.scheme_hash
print(loaded.scheme_hash)
```

В этом примере `od_use` получает значение `"both"`, а `scheme_hash` равен `3b0824a08e752ede733fb0f619e1b4b4ebb0ff0ac18a161e6f2c83d1971bd44e`. Хеш учитывает версию формата, имя архитектуры и все эффективные параметры схемы. Сохраняйте документ целиком, включая поля со значениями по умолчанию. Веса в него не входят. Зарегистрировать схему можно через `project.schemes.publish(architecture, scheme)`. При совпадении полного описания сервис вернёт ту же SCH.

## Эксперименты и единый каталог исследований

В [постоянном режиме](docs/specifications/experiment-persistence.md) доступны два пути. Можно зарегистрировать результат собственного `Trainer.fit` и впоследствии использовать его в эксперименте. Можно сначала сохранить сам эксперимент и план. Для экспорта модели в отдельный каталог по-прежнему подходит [ноутбук 03](notebooks/03_models/03_training.ipynb).

Одна исследовательская задача может объединять несколько EXP. У каждого EXP фиксируются вопрос, гипотеза, условия сравнения, источники, повторы и вычислительный план. Одно условие с парой seed даёт логический Run. У плана может быть несколько исполнений. У каждого исполнения свои попытки и ссылки на фактические результаты. При изменении научной постановки создаётся новый EXP.

### Как начать и продолжить эксперимент

[Ноутбук 06](notebooks/04_experiments/06_persistent_experiment.ipynb) предназначен для ядра `tes-cpu`. При обновлении пакета и SQL перезапустите ядро до первого обращения к реестру. Для постоянной записи используется SQLite v14. [Проверка совместимости и порядок обновления](docs/specifications/sqlite-registry.md#совместимость-чтения).

| Значение `MODE` | Действия при выполнении всех ячеек |
|---|---|
| `"off"` | Показывает настройки. Проект не открывается |
| `"demo"` | Создаёт отдельный временный проект, разбиение 4/2/2 и сравнивает ширину Flat MLP 8 и 16. Печатает путь и идентификаторы для возврата к результатам |
| `"project"` | С `ROOT` и `SPL_ID` проверяет новую постановку. С `ROOT` и `EXECUTION_ID` показывает существующее исполнение. Для продолжения отдельно вызовите `state = api.resume(execution_id)` |

Используйте `api = project.experiments`. Сохраните постановку через `api.publish(**request)`, затем запишите идентификатор из `api.start(exp_id)` до начала расчёта. Вызов `api.execution(execution_id)` читает состояние, `api.resume(execution_id)` продолжает то же исполнение. Вызов `api.execute(exp_id)` начинает новое исполнение. Источники и критерии [сквозной проверки](docs/tasks/EXP-003-acceptance.md) приведены отдельно.

Обычный запуск ноутбука останавливается на val. Решение `select`, согласие `approve_test` и раскрытие `evaluate_test` разделены. Если доступ к образцам test уже зарегистрирован, а проверяемой копии отчёта нет, автоматического повторного чтения не будет.

### Схемы, обучения, модели и оценки

| Объект | Содержание |
|---|---|
| `artifacts/schemes/SCH-0001/` | Версия архитектуры и полная схема с эффективными параметрами |
| Training в SQLite | Конкретный fit с UUID, ссылками на SCH и SPL, параметрами, seed, версиями и выбором эпохи |
| `artifacts/models/MDL-0001/` | `provenance.json` и переносимый `bundle/` с `model.json`, `weights.f64` и `model.sha256` |
| `artifacts/evaluations/EVL-0001/` | Процедура, конкретная MDL, раздел SPL, отчёт с метриками и хешами прогнозов |
| `artifacts/experiments/EXP-001/` | `specification.json`, `configuration.json` и `plan.json`, зафиксированные до вычислений |

У каждого пакета есть `files.manifest.json`. Для ручного обучения используйте `project.models.publish(result)` после `Trainer.fit`. В постоянном режиме тот же сервис автоматически публикует модель перед оценкой. Training и первая MDL регистрируются в общей транзакции. Повторное сохранение результата возвращает прежние ID. Каждый новый fit получает свой UUID, даже если веса совпали.

Пример для уже открытого проекта с текущим реестром и результатом обучения на опубликованном SPL. Публикация модели также зарегистрирует схему.

```python
model = project.models.publish(result)
validation = project.evaluations.evaluate(model.reference, partition="val")
score = project.evaluations.publish(validation)
restored = project.evaluations.load(score.reference)
print(model.model_id, score.evaluation_id, restored.report.to_dict()["summary"])
```

Вычислительный ключ помогает найти кандидатов для повторного использования. Проверяются та же публикация SPL, схема, представление, правила обучения, версии, обе seed и целостность конкретного результата. Повторная ссылка на модель сохраняет происхождение и не добавляет независимого наблюдения. При смене процедуры оценки можно создать другую EVL без переобучения. Для анализа по дугам понадобятся значения прогнозов или разрешённое повторное вычисление.

## Анализ архива из JupyterLab

Для просмотра сохранённого исполнения в новом ядре откройте проект и укажите идентификатор исполнения `EXECUTION_ID`. [Индекс наблюдений](docs/tasks/EXP-004.1.1.md) включает все запланированные позиции, даже если обучение ещё не началось.

~~~python
from transport_equilibrium.analysis import AnalysisDataset

state = project.experiments.execution(EXECUTION_ID)
snapshot = AnalysisDataset.from_execution(state)
print(snapshot.overview())
row = snapshot.observation(case_index=0, repetition_index=0)
print(row.group_path, row.training.status, row.evaluation.status)
if row.evaluation.blocked_by:
    print(snapshot.node(row.evaluation.blocked_by).error)
~~~

`snapshot.observations()` возвращает позиции в порядке плана, `snapshot.conditions()` показывает плановые пары seed и пары, для которых есть ссылка на оценку. Оба индекса начинаются с нуля. После продолжения исполнения прочитайте состояние заново и создайте новый снимок. Прежний снимок сохраняет исходные сведения.

Если две ветви используют одну оценку, `snapshot.overview()` показывает две позиции со ссылкой и одну уникальную EVL. Снимок строится из готового Execution в памяти. Само чтение Execution может проверять закреплённые входы. Присутствие ссылки в индексе не гарантирует целостности файлов.

**Дальнейшая разработка.** [Summary](docs/specifications/analysis-summary.md) даст быстрый обзор результатов каждого повтора. В [EXP-004.1.2.1](docs/tasks/EXP-004.1.2.1.md) запланированы проверка Training и MDL, происхождение и учёт повторного использования. Затем появятся итоговые метрики EVL и общий вызов `ds.summarize(project)`. Этот вызов ещё не реализован. [Details](docs/specifications/analysis-dataset.md) откроет историю по эпохам и отдельные образцы. Статистика между повторами и итоговый отчёт относятся к более поздним этапам.

Для `05_analysis/` и исследовательских ноутбуков `06_research/` планируются фильтры по эксперименту, сети, схеме, разбиению, seed, метрике и статусу. Выгрузка в pandas DataFrame с ID источников будет доступна по запросу. Стандартные операции не потребуют ручного SQL.

**Пример сравнения двух исследований EXP-008 и EXP-016.** Сначала выбираем оценки двух экспериментов. Сверяем фактический состав теста, условия обучения, версии и единицы метрик, тип прогноза и обработку потока. Показываем различия рядом с результатами. Несопоставимые оценки выводим раздельно. Позиции с общими результатами сохраняются. Повторное использование одной публикации не увеличивает число независимых повторений.

История по эпохам позволяет наложить выбранные кривые или разнести их по панелям. Для новых срезов по дорогам и спросу нужны прогнозы с привязкой к образцам и дугам. Если детализации нет, интерфейс сообщает, какую оценку потребуется выполнить. Графики строятся по запросу. Выбранные рисунки сохраняются вместе с ID источников, фильтрами и параметрами построения. Таблицы можно экспортировать для дальнейшего анализа.

## Инварианты при загрузке

Перед генерацией меток и обучением проверяются: совпадение числа узлов и рёбер во всех файлах; уникальность ID; существование каждого ребра из `edges.csv` в `topology.npz`; совпадение порядка `edge_id`; конечность и допустимые диапазоны параметров; форма и неотрицательность `demand` и `equilibrium_flow`; отсутствие спроса на диагонали; соответствие CSV фактическим NPZ; качество решения солвера; совпадение хешей. Для разных значений `N` и `E` формы массивов могут различаться, но эти правила остаются одинаковыми.

Это спецификация планируемого формата. Существующий `data/generated/network_0` принадлежит прежней реализации и не переименовывается автоматически: его перенос потребует отдельного проверяемого шага.
