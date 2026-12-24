# EXP-003 · Приёмка постоянного режима

Планировщик_1 · 24 декабря 2026 г. · [Спецификация](../specifications/experiment-persistence.md) · [Реестр](../specifications/sqlite-registry.md#совместимость-чтения) · [Дорожная карта](../architecture/project-roadmap.md)

Проверены [историческое чтение](EXP-003.2.2.1.md) и [задания до конца EXP-003](EXP-003.2.2.2-9.md). Планы согласованы с Исполнителем_1. Правила независимости повторов, выбора и защиты test сверены с Теор_Помощником. Все проверки используют одноразовые проекты. Реальный архив и реестр пользователя не открывались и не обновлялись.

## Как повторить работу

Откройте [ноутбук 06](../../notebooks/04_experiments/06_persistent_experiment.ipynb) в ядре `tes-cpu`. При обновлении пакета с SQL перезапустите ядро. Сначала проверьте состояние проекта и `project.registry.migrations.plan()`. Для записи нужна текущая схема v14. Изучите план, создайте резервную копию существующего проекта перед обновлением и применяйте миграции отдельно. Ноутбук по умолчанию не запускает расчёты.

~~~text
Project.schemes      → SCH (полное описание)
Project.models       → Training + MDL (один fit, один UUID)
Project.evaluations  → EVL (точная MDL, SPL, процедура и отчёт)
Project.experiments  → EXP (постановка, ссылки, план)
                       ├─ start → execution_id → resume → выходы MDL и EVL
                       └─ select → решение → approve_test → evaluate_test
~~~

Запишите `experiment_id` и `execution_id` до длительных вычислений. Для просмотра служит `execution(eid)`, для продолжения — `resume(eid)`. Вызов `execute(exp_id)` начинает ещё одно исполнение. Для подтверждающей оценки дополнительно нужен `decision_id`. Разрешение принимает исследователь. Само раскрытие необратимо фиксируется до чтения.

## Приёмочные сценарии

| Область | Проверка и результат |
|---|---|
| v6–v14 | Разрешены только проверенные операции чтения. На заполненных v8 и v9 запрет записи до явной миграции подтверждён. После обновления сохранились UUID, ссылки на DS и SPL, идентичность условия и SCH. В новом процессе без torch воспроизведён сохранённый план. |
| SCH | Схемы проверены с учётом умолчаний. Конкуренция двух процессов и повтор занятого запроса дали одну каноническую схему и один резерв. Технический объект без предметной строки не считается схемой. |
| Training и MDL | Два отдельных fit с одинаковыми весами дали разные UUID и MDL. Повтор публикации вернул исходную ссылку. Автономный экспорт совпал с bundle побайтно. Изменение состояния KAN или истории отвергнуто. Проверены обе seed вплоть до предела uint64. |
| EVL и EXP | Отчёт совпал с прямой оценкой. Повторная загрузка прошла без чтения физических образцов. Изменение гипотезы через fork дало новый EXP со ссылкой на родителя. Оригинальный план сохранился. |
| Повторное использование | При одной подходящей ручной MDL понадобилось пять новых fit. Для другого опубликованного SPL перенос запрещён. Новое исполнение reuse_only вернуло те же 12 выходов без нового fit. Повторное использование не увеличивает объём научной выборки. |
| Обрыв выполнения | Четыре дочерних процесса остановлены вызовом `os._exit` внутри транзакции и после фиксации MDL и EVL. Пятый завершил тот же запуск. Получены один Training, одна MDL, одна EVL, две попытки и два выхода. Отдельно проверены стадии до резерва, Reserved, Writing, Prepared, Published и потеря ответа после регистрации. |
| Выбор и допуск | Для каждого полного условия обязательны те же пары seed и та же процедура val. Дубликат пути Design не удвоил вес. При пропуске повтора или порче доказательств проигравшего варианта допуск заблокирован. Равенство разрешается по возрастанию condition_hash. |
| История test | Проверены пересечения по образцам, задачам, парам и эффективным ключам с транзитивными связями. Общая сеть запрещена в обоих порядках сочетания unseen_network и random_problem. Две независимые задачи random_problem могут использовать ту же сеть. |
| Сбой внутри регистрации test | После аварийного выхода в первом из трёх повторов зарегистрирован сохранённый отчёт и выполнены только два оставшихся прогноза. У решения три обращения и три EVL. Повтор тех же результатов обошёлся без прогнозов. Попытка повторного раскрытия под другим решением отклонена. Если достоверного результата нет, повторное физическое чтение запрещено. |

### Контроль HetGAT-C

Временный проект содержит граф 1 × 3, 8 образцов и SPL с 4 train, 2 val и 2 test. Использованы два декодера MLP и KAN из [примера decoder](EXP-001.1.examples.json), одна эпоха и три пары seed. Это проверка исполнения и происхождения данных. Такой объём не позволяет судить о преимуществе архитектур.

| Сценарий | Новых fit | Всего MDL | Всего val EVL |
|---|---:|---:|---:|
| Запуск с нуля, 21 операция и 6 привязок | 6 | 6 | 6 |
| Отдельный проект с одной совместимой ручной MDL | 5 | 6 | 6 |
| Второе исполнение того же EXP по reuse_only | 0 | 6 | 6 |

Шесть значений `val.mae_smp` совпали с запуском в памяти. Для серии с ручной моделью также совпали первые 16 шестнадцатеричных знаков хешей 12 прогнозов. Выбор из установленной сборки повторён независимым подсчётом средних с весом ⅓. Три итоговые оценки test привязаны к выбранному условию и отдельному решению.

## Проверки и границы

Среда проверки — Windows, CPython 3.13.12, SQLite 3.50.4. Модели исполнялись на CPU. Основная среда `.venv` не требовала установки torch, для обучения и полной регрессии использована `.venv-proto`.

| Команда или инструмент | Результат |
|---|---|
| `python -I -B -X utf8 -m pytest --collect-only -q -p no:cacheprovider tests` | 2 173 проверки в 121 файле итоговой версии |
| `python -I -B -X utf8 -m pytest -q -rs -p no:cacheprovider --tb=short` с раздельными списками файлов и временными `--basetemp` | В группе из 71 файла прошли 1 510 проверок. Во второй группе из 49 файлов было 655 успешных проверок и единственная ошибка в тесте будущей версии, собранном до исправления. Исправленная группа тестов реестра проверена отдельно. |
| Та же команда для `test_registry_check.py` | 32 passed после исправления фикстуры. Прежняя вставка версии 9 нарушала уникальность при наличии 0009. Теперь тест вставляет следующий номер после максимального и проверяет прежний код NEWER. |
| `pytest` для `test_disclosure_recovery.py`, `test_selection_evidence.py` и `test_test_decisions.py` | 13 passed на исправленной копии. В том числе 7 добавленных проверок. Контрольные суммы исходников и тестов повторно сверены после переноса. |
| `python -I -B -m pip check` | Обе среды без конфликтов |
| `python -I -B -m pip wheel --no-index --no-deps --no-cache-dir --no-build-isolation` с временной копией исходников и `pip install --target` без внешних зависимостей | Пакет установлен вне дерева проекта. Сверены 196 файлов Python и 14 миграций, отдельно проверен их импорт с `-S` без численных библиотек. Для проверки моделей установку подключали к зависимостям CPU. |
| `nbformat.validate`, `nbclient.NotebookClient` и ядро `tes-cpu` | Ноутбуки 05 и 06 прошли с безопасными настройками. Для 06 отдельно проверены off, demo, возврат по execution_id и просмотр SPL в четырёх ядрах. Учебная Flat MLP дала 9 операций, 2 модели и 2 оценки. При возврате 86 файлов не изменились, раскрытий test было 0. |
| `Get-FileHash -Algorithm SHA256`, `hashlib`, `zipfile` | Проверены перенос семи заключительных файлов, состав wheel, неизменность старых миграций и контрольные суммы существующих ноутбуков. |

Серии пересекаются. Все 2 173 собранных теста покрыты с учётом повторных проверок. Единого запуска всей серии после переноса семи файлов не было. При обновлении Python-модулей и SQL во время одного из ранних запусков сработал отказ несовместимости. В новом процессе проверка прошла. Для длительных прогонов использовались раздельные копии.

Ядро Jupyter при запуске вывело предупреждения о локальном транспорте TCP и цикле событий Windows. Все ячейки завершились. Проверка не включала удалённое исполнение, потерю питания, обучение на GPU или оценку научного качества. Процесс возобновляется между операциями. Прерванное обучение без сохранённых весов повторяется с исходными seed. Уровень доступа к test регулируется в API экспериментов, за пределами него исследователь сохраняет прямой доступ к собственным файлам. Подготовка сравнительных отчётов относится к EXP-004.

## Состав изменений

Сравнение с началом EXP-003.2.2.1 охватывает исходники, тесты, конфигурацию, ноутбуки, документацию и метаданные пакета. Исходные SQL-ресурсы 0001–0008, существующие ноутбуки, pyproject.toml и параметры проекта сохранены. Файлы не удалялись.

### Добавлены (45)

- [`docs/tasks/EXP-003-acceptance.md`](../../docs/tasks/EXP-003-acceptance.md)
- [`docs/tasks/EXP-003.2.2.2-9.md`](../../docs/tasks/EXP-003.2.2.2-9.md)
- [`notebooks/04_experiments/06_persistent_experiment.ipynb`](../../notebooks/04_experiments/06_persistent_experiment.ipynb)
- [`src/transport_equilibrium/artifacts/documents.py`](../../src/transport_equilibrium/artifacts/documents.py)
- [`src/transport_equilibrium/artifacts/evaluations/__init__.py`](../../src/transport_equilibrium/artifacts/evaluations/__init__.py)
- [`src/transport_equilibrium/artifacts/evaluations/service.py`](../../src/transport_equilibrium/artifacts/evaluations/service.py)
- [`src/transport_equilibrium/artifacts/evaluations/validation.py`](../../src/transport_equilibrium/artifacts/evaluations/validation.py)
- [`src/transport_equilibrium/artifacts/experiments/__init__.py`](../../src/transport_equilibrium/artifacts/experiments/__init__.py)
- [`src/transport_equilibrium/artifacts/experiments/choice.py`](../../src/transport_equilibrium/artifacts/experiments/choice.py)
- [`src/transport_equilibrium/artifacts/experiments/decisions.py`](../../src/transport_equilibrium/artifacts/experiments/decisions.py)
- [`src/transport_equilibrium/artifacts/experiments/execution.py`](../../src/transport_equilibrium/artifacts/experiments/execution.py)
- [`src/transport_equilibrium/artifacts/experiments/recovery.py`](../../src/transport_equilibrium/artifacts/experiments/recovery.py)
- [`src/transport_equilibrium/artifacts/experiments/reports.py`](../../src/transport_equilibrium/artifacts/experiments/reports.py)
- [`src/transport_equilibrium/artifacts/experiments/service.py`](../../src/transport_equilibrium/artifacts/experiments/service.py)
- [`src/transport_equilibrium/artifacts/experiments/validation.py`](../../src/transport_equilibrium/artifacts/experiments/validation.py)
- [`src/transport_equilibrium/artifacts/models/__init__.py`](../../src/transport_equilibrium/artifacts/models/__init__.py)
- [`src/transport_equilibrium/artifacts/models/loading.py`](../../src/transport_equilibrium/artifacts/models/loading.py)
- [`src/transport_equilibrium/artifacts/models/provenance.py`](../../src/transport_equilibrium/artifacts/models/provenance.py)
- [`src/transport_equilibrium/artifacts/models/publication.py`](../../src/transport_equilibrium/artifacts/models/publication.py)
- [`src/transport_equilibrium/artifacts/models/service.py`](../../src/transport_equilibrium/artifacts/models/service.py)
- [`src/transport_equilibrium/artifacts/schemes/service.py`](../../src/transport_equilibrium/artifacts/schemes/service.py)
- [`src/transport_equilibrium/registry/repositories/decisions.py`](../../src/transport_equilibrium/registry/repositories/decisions.py)
- [`src/transport_equilibrium/registry/repositories/evaluations.py`](../../src/transport_equilibrium/registry/repositories/evaluations.py)
- [`src/transport_equilibrium/registry/repositories/executions.py`](../../src/transport_equilibrium/registry/repositories/executions.py)
- [`src/transport_equilibrium/registry/repositories/experiments.py`](../../src/transport_equilibrium/registry/repositories/experiments.py)
- [`src/transport_equilibrium/registry/repositories/models.py`](../../src/transport_equilibrium/registry/repositories/models.py)
- [`src/transport_equilibrium/registry/repositories/schemes.py`](../../src/transport_equilibrium/registry/repositories/schemes.py)
- [`src/transport_equilibrium/registry/sql/migrations/0009_schemes.sql`](../../src/transport_equilibrium/registry/sql/migrations/0009_schemes.sql)
- [`src/transport_equilibrium/registry/sql/migrations/0010_models.sql`](../../src/transport_equilibrium/registry/sql/migrations/0010_models.sql)
- [`src/transport_equilibrium/registry/sql/migrations/0011_evaluations.sql`](../../src/transport_equilibrium/registry/sql/migrations/0011_evaluations.sql)
- [`src/transport_equilibrium/registry/sql/migrations/0012_experiments.sql`](../../src/transport_equilibrium/registry/sql/migrations/0012_experiments.sql)
- [`src/transport_equilibrium/registry/sql/migrations/0013_executions.sql`](../../src/transport_equilibrium/registry/sql/migrations/0013_executions.sql)
- [`src/transport_equilibrium/registry/sql/migrations/0014_decisions.sql`](../../src/transport_equilibrium/registry/sql/migrations/0014_decisions.sql)
- [`src/transport_equilibrium/training/identity.py`](../../src/transport_equilibrium/training/identity.py)
- [`tests/integration/test_disclosure_recovery.py`](../../tests/integration/test_disclosure_recovery.py)
- [`tests/integration/test_evaluation_publication.py`](../../tests/integration/test_evaluation_publication.py)
- [`tests/integration/test_execution_recovery.py`](../../tests/integration/test_execution_recovery.py)
- [`tests/integration/test_experiment_publication.py`](../../tests/integration/test_experiment_publication.py)
- [`tests/integration/test_model_publication.py`](../../tests/integration/test_model_publication.py)
- [`tests/integration/test_persistent_execution.py`](../../tests/integration/test_persistent_execution.py)
- [`tests/integration/test_registry_read_compatibility.py`](../../tests/integration/test_registry_read_compatibility.py)
- [`tests/integration/test_scheme_publication.py`](../../tests/integration/test_scheme_publication.py)
- [`tests/integration/test_selection_evidence.py`](../../tests/integration/test_selection_evidence.py)
- [`tests/integration/test_test_decisions.py`](../../tests/integration/test_test_decisions.py)
- [`tests/unit/test_registry_read_policy.py`](../../tests/unit/test_registry_read_policy.py)

### Обновлены (29)

- [`PROGRESS_CREATED.md`](../../PROGRESS_CREATED.md)
- [`README.md`](../../README.md)
- [`docs/architecture/experiments.md`](../../docs/architecture/experiments.md)
- [`docs/architecture/layout.md`](../../docs/architecture/layout.md)
- [`docs/architecture/project-roadmap.md`](../../docs/architecture/project-roadmap.md)
- [`docs/specifications/experiment-persistence.md`](../../docs/specifications/experiment-persistence.md)
- [`docs/specifications/sqlite-registry.md`](../../docs/specifications/sqlite-registry.md)
- [`docs/tasks/EXP-003.2.2.1.md`](../../docs/tasks/EXP-003.2.2.1.md)
- [`src/transport_equilibrium/artifacts/references.py`](../../src/transport_equilibrium/artifacts/references.py)
- [`src/transport_equilibrium/datasets/publication.py`](../../src/transport_equilibrium/datasets/publication.py)
- [`src/transport_equilibrium/experiments/identity.py`](../../src/transport_equilibrium/experiments/identity.py)
- [`src/transport_equilibrium/experiments/validation.py`](../../src/transport_equilibrium/experiments/validation.py)
- [`src/transport_equilibrium/project.py`](../../src/transport_equilibrium/project.py)
- [`src/transport_equilibrium/registry/repositories/datasets.py`](../../src/transport_equilibrium/registry/repositories/datasets.py)
- [`src/transport_equilibrium/registry/repositories/identifiers.py`](../../src/transport_equilibrium/registry/repositories/identifiers.py)
- [`src/transport_equilibrium/registry/repositories/publications.py`](../../src/transport_equilibrium/registry/repositories/publications.py)
- [`src/transport_equilibrium/registry/repositories/splits.py`](../../src/transport_equilibrium/registry/repositories/splits.py)
- [`src/transport_equilibrium/splitting/publication.py`](../../src/transport_equilibrium/splitting/publication.py)
- [`src/transport_equilibrium/storage/integrity.py`](../../src/transport_equilibrium/storage/integrity.py)
- [`src/transport_equilibrium/storage/manifest.py`](../../src/transport_equilibrium/storage/manifest.py)
- [`src/transport_equilibrium/training/trainer.py`](../../src/transport_equilibrium/training/trainer.py)
- [`tests/integration/test_dataset_migration.py`](../../tests/integration/test_dataset_migration.py)
- [`tests/integration/test_generation_series.py`](../../tests/integration/test_generation_series.py)
- [`tests/integration/test_migrations_sqlite.py`](../../tests/integration/test_migrations_sqlite.py)
- [`tests/integration/test_project_registry.py`](../../tests/integration/test_project_registry.py)
- [`tests/integration/test_registry_check.py`](../../tests/integration/test_registry_check.py)
- [`tests/integration/test_registry_schema.py`](../../tests/integration/test_registry_schema.py)
- [`tests/integration/test_split_package.py`](../../tests/integration/test_split_package.py)
- [`tests/unit/test_migrations.py`](../../tests/unit/test_migrations.py)
