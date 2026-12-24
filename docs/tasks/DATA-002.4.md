# DATA-002.4 и DATA-002.5. Публикация SPL, восстановление и чтение

Исполнитель_1 · 23 декабря 2026 года · DATA-002.4 и DATA-002.5 приняты

Основание — [Split § 5–9](../specifications/splitting.md), [поиск и хеши](../specifications/split-search.md), [принятый аудит](DATA-002.2.2.2.md), [публикация DS](../specifications/dataset-publication.md) и [доступ к DS](../specifications/dataset-access.md). Граница этапа — чтение разделов и ноутбуки подготовки данных. Не переходить к DataModule, адаптерам, моделям и обучению.

## План и сохранность

До изменений согласовать с Планировщиком_1 план, интерфейсы, хеши, SQL, транзакции и восстановление, зависимости и замеры. Зафиксировать состояние файлов и SHA-256 миграций 0001–0007. При тех же исходниках базой служат 1416 passed. Работать только на временных проектах и БД. Не открывать и не обновлять рабочий реестр, пользовательские данные и архив. Не изменять существующие пользовательские ноутбуки. Добавить только два новых проектных ноутбука по § 7, если путей ещё нет. По каждому блоку оставлять отчёт с проверками для независимой приёмки.

## 1. DATA-002.4. Схема и пакет

- Миграция 0008 как пакетный ресурс. Таблицы STRICT splits, split_members, split_publication_plans. Штатные ссылки на объект, DS и участников DS, уникальность назначения и проверка раздела. Проверить реальные номера, ключи, порядок и хеши, а не только K. Для seed каноническая десятичная строка uint64, ограничения формата и диапазона. Сохранить историю миграций. Свежая БД v8, явная миграция v7→v8 с уже опубликованным DS и откатом. Никаких автоматических миграций. Обновить только необходимые ожидания тестов версий, не ослаблять старые проверки.
- Реализовать пакет data/splits/SPL-XXXX/ по § 6. Обязательны штатный files.manifest.json, specification.json, train.npy, validation.npy, test.npy и audit.json. Числовые части SMP в каноническом порядке исходного индекса, одномерный little-endian int64, без pickle, длины и размеры проверять до распаковки. Исключить лишние файлы, небезопасные пути, подмены, неканонические данные и самоссылки хешей. Не копировать G, NET, BLK и HDF5.
- Для audit.png принять решение о производном изображении. Создавать его отдельным экспортом по запросу в каталоге попытки вместе с отчётом и данными кандидата. Не изменять неизменяемый опубликованный пакет при перерисовке. Показать размеры, доли, распределения и пересечения с подписями. Числа брать из того же отчёта, сохранить диагностику failed/blocked. Допустима явно указанная опциональная зависимость для визуализации. Базовые импорты без тяжёлых библиотек.
- Задокументировать состав и версию split_hash и publication_hash, сохранить source, specification, assignment, preview и audit из принятого контракта, хеши массивов и связи с источником. Для переносимости не включать абсолютные пути в идентичность. Проверить повторы и перенос проекта.

## 2. DATA-002.4. Публикация и восстановление

- project.splits.publish(preview, *, audit, request_key). До резерва требовать положительный аудит именно этого кандидата и подтверждать его повторной независимой проверкой по текущему DS. Не доверять флагу, подменённым хешам, счётчикам и ID. При отказе не выдавать SPL. На финальной регистрации исключить гонку смены источника. Сопоставлять актуальные SQL-связи и статус в той же транзакции.
- Переиспользовать PublicationService, блокировки, фазовые переходы, staging и идемпотентность DS. Зафиксировать проверяемый постоянный план с резервом атомарно. Назначение восстанавливается из плана, без поиска и случайности. Защитить лимиты, идентичность обработчика, конфликт request_key, чужие файлы, конкурентную публикацию. Проверка Prepared до переноса и проверка уже перенесённой цели обязательны. Регистрация SPL, индекса, удаление плана и переход в Registered атомарны. Повтор с тем же ключом возвращает исходный результат, при другой идентичности — явный конфликт.
- project.splits.recover(*, request_key) обрабатывает Reserved, Writing, Prepared до/после переноса, Published и Registered. При зарегистрированном объекте план больше не нужен, обязательна полная проверка файлов и SQL. Отчёт о восстановлении сохраняет ID и исходные хеши. Не удалять конфликтующие цели и чужие рабочие папки. Протестировать аварийное завершение отдельных процессов до/после публикации и в транзакции, включая после удаления плана, затем восстановление из нового процесса по корню и ключу. Убедиться в отсутствии частичных SQL-строк. Проверить гонки и повреждение плана, пакета, исходного DS, неизвестный ключ и чужой тип объекта.

## 3. DATA-002.5. Доступ и работа из Jupyter

- project.splits.load(split_id) возвращает проверенный неизменяемый Split и train, val, test как DatasetView. Проверить проект, регистрацию и полный состав пакета с SQL, актуальность DS, точное членство, порядок и источник. При повреждении — диагностируемый отказ, никаких автоматических исправлений. Подтверждать привязку при дальнейшем чтении, не выдавать данные из чужого проекта или раздела.
- len, позиционный доступ, load_sample с проверкой членства, iter_metadata, iter_samples, iter_batches с лимитами и закрытием ресурсов. Сохранить исходные позиции, порядок дуг, ленивость, группировку I/O по блокам и повторное использование G/NET в батче через действующий механизм Dataset. Не читать физические массивы при открытии и просмотре метаданных. Проверить разреженные и чередующиеся позиции, ошибки, прерывание, остаточную порцию, отсутствие посторонних SMP и неизменность дерева.
- Новые notebooks/02_data_preparation/03_split_builder.ipynb и 04_split_audit.ipynb. Минимальные параметризованные ячейки с пояснениями на русском. Явный корень и ID, редактируемая общая постановка, seed и допуски, причины отказа, таблицы и визуализация, повторяемый переход между независимыми ядрами, проверка кандидата и чтение результата. Запись только явным действием исследователя. По умолчанию безопасный запуск на одноразовых данных либо отключённая запись. Без скрытой миграции и автоматического изменения реестра. Исполнить оба сценария на временном корне в независимых процессах, проверить неуспех, публикацию, повтор и загрузку.

## 4. Сдача

Тесты по контрольным точкам, затем полный pytest из корня, профильные тесты из docs, pip check, сборка wheel и установка вне проекта с ресурсом 0008 и сквозной проверкой. Проверить, что старые миграции побайтно неизменны. Обновить README и PROGRESS_CREATED, техническое описание пакета, восстановления, экспорта и интерфейсов. Указать все файлы, команды, результаты, ограничения. Остановиться на независимой приёмке, не добавлять DATA-003 или правила для моделей.

## Приёмка DATA-002.2.2.1 – DATA-002.5

Все этапы приняты 23 декабря 2026 года. Полные прогоны Исполнителя_1 из корня проекта дали 1393, 1416 и 1438 passed. Новые проверки из docs — 15, 23 и 22 passed соответственно. Полный путь через установленный wheel проверен в чистой среде, включая ресурс миграции и визуализацию. 11 запусков ноутбуков в отдельных ядрах. SHA-256 исходных миграций 0001–0007 совпадают. Рабочий реестр не мигрировали.

~~~powershell
.\.venv\Scripts\python.exe -I -B -m pytest -q -rs -p no:cacheprovider
.\.venv\Scripts\python.exe -I -m pip check
~~~

Планировщик_1 независимо запускал pytest с теми же параметрами и --tb=short для следующих наборов. Имена приведены без префикса test_split_ и расширения .py, кроме отдельно указанных проверок миграции.

| Проверка | Файлы в tests/unit и tests/integration | Результат |
|---|---|---:|
| Построение | construction, construction_projects, allocation, allocation_projects | 31 passed |
| Поиск и аудит | search, preview, preview_projects, audit, audit_projects | 23 passed |
| Пакет и миграция | test_split_package.py, test_dataset_migration.py, test_registry_schema.py, test_migrations.py | 56 passed |
| Публикация и представления | publication, views | 18 passed |
| Экспорт | exports | 2 passed |

Дополнительно выполнены контрольные сценарии через python -I -B -X utf8 на одноразовых проектах. На 18 SMP проверены 24 построения, точные суммы и отклонение подменённых назначений и кодов остановки после пересчёта хешей. На 12 SMP с seed 2⁶⁴−1 проверены отказ до резерва при ложном аудите, повтор, восстановление, SQL-связи, NPY, порции 3/3/2, чужой SMP, сравнение спроса и потоков с DS и повреждение test.npy. Независимо проверены оба ноутбука, обычный экспорт без графики и восстановление типов диагностики двух заблокированных попыток. pip check без конфликтов.

Ограничения. Эвристика может пропустить решение. Полная проверка пакета выполняется при load, затем порции проверяют соответствующие привязки. Рабочий экспорт прерванной попытки требует нового ключа. Для PNG нужна опциональная группа visualization. Явный recover повреждённого зарегистрированного пакета может пометить объект invalid. Реализация остановлена перед связью Split с DataLoading и адаптерами моделей.

### Изменённые и новые файлы

Сравнение с состоянием до DATA-002.2.2.1. Всего 52 файлов, удалений нет.

~~~text
PROGRESS_CREATED.md
README.md
docs/architecture/project-roadmap.md
docs/specifications/split-search.md
docs/specifications/splitting.md
docs/tasks/DATA-002.2.2.1.md
docs/tasks/DATA-002.2.2.2.md
docs/tasks/DATA-002.4.md
notebooks/02_data_preparation/03_split_builder.ipynb
notebooks/02_data_preparation/04_split_audit.ipynb
pyproject.toml
src/transport_equilibrium/registry/repositories/identifiers.py
src/transport_equilibrium/registry/repositories/splits.py
src/transport_equilibrium/registry/sql/migrations/0008_splits.sql
src/transport_equilibrium/splitting/__init__.py
src/transport_equilibrium/splitting/access.py
src/transport_equilibrium/splitting/allocation.py
src/transport_equilibrium/splitting/audit.py
src/transport_equilibrium/splitting/audit_records.py
src/transport_equilibrium/splitting/candidates.py
src/transport_equilibrium/splitting/construction.py
src/transport_equilibrium/splitting/export.py
src/transport_equilibrium/splitting/files.py
src/transport_equilibrium/splitting/hashes.py
src/transport_equilibrium/splitting/identity.py
src/transport_equilibrium/splitting/plan.py
src/transport_equilibrium/splitting/preview.py
src/transport_equilibrium/splitting/publication.py
src/transport_equilibrium/splitting/search.py
src/transport_equilibrium/splitting/service.py
src/transport_equilibrium/splitting/snapshot.py
src/transport_equilibrium/splitting/split.py
src/transport_equilibrium/splitting/view.py
tests/integration/split_recovery_worker.py
tests/integration/test_dataset_migration.py
tests/integration/test_generation_series.py
tests/integration/test_migrations_sqlite.py
tests/integration/test_project_registry.py
tests/integration/test_registry_check.py
tests/integration/test_registry_schema.py
tests/integration/test_split_audit_projects.py
tests/integration/test_split_construction_projects.py
tests/integration/test_split_exports.py
tests/integration/test_split_package.py
tests/integration/test_split_preview_projects.py
tests/integration/test_split_publication.py
tests/integration/test_split_views.py
tests/unit/test_migrations.py
tests/unit/test_split_audit.py
tests/unit/test_split_construction.py
tests/unit/test_split_preview.py
tests/unit/test_split_search.py
~~~