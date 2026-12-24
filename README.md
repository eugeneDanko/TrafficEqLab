# TrafficEqLab

**Neural Network Modeling of Traffic Equilibrium**

TrafficEqLab — среда для вычислительных экспериментов с транспортными сетями. Она генерирует дорожный граф и спрос между пунктами, рассчитывает равновесные потоки методом Франка — Вульфа и позволяет сравнивать прогнозы нейронных сетей на одном разбиении данных.

В учебном примере можно пройти весь путь от генерации восьми задач до обучения двух моделей, сохранения их весов и проверки на валидационной выборке. Внешние наборы данных и видеокарта не нужны.

## Быстрый старт

Для полного цикла используйте **Windows x64, CPython 3.13 и PowerShell**. На Linux и macOS операции блокировки и атомарной публикации пока не поддерживаются. Для больших экспериментов выбирайте локальный диск со свободным местом.

```powershell
git clone https://github.com/eugeneDanko/TrafficEqLab.git
Set-Location TrafficEqLab
py -3.13 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -e ".[generation,prototype,visualization,notebook,dev]"
& $python -m pip check
& $python -m ipykernel install --sys-prefix --name tes-cpu --display-name "TES CPU (PyTorch)"
& $python -m ipykernel install --sys-prefix --name transport-equilibrium --display-name "Python (Transport Equilibrium)"
& $python -m jupyterlab
```

Откройте [ноутбук 06](notebooks/04_experiments/06_persistent_experiment.ipynb) с ядром **TES CPU (PyTorch)**. В первой ячейке кода замените `MODE = "off"` на `MODE = "demo"` и выполните все ячейки.

Ноутбук создаст отдельный временный проект, разделит задачи в соотношении 4/2/2 и сравнит две сети Flat MLP со скрытыми слоями шириной 8 и 16. При успешном завершении появятся статус `SUCCEEDED` и две строки результатов валидации. Тестовая часть останется закрытой. Одна эпоха в этом примере служит для проверки работы программы.

## Работа с проектом

| Действие | Где начать |
| --- | --- |
| Проверить установку и создать временный реестр | [Обзор проекта](notebooks/00_project_overview.ipynb) |
| Выбрать топологию, параметры дорог и спрос | [Генератор](notebooks/01_generation/00_quickstart.ipynb) |
| Подготовить выборку и проверить разделение данных | [Разбиение](notebooks/02_data_preparation/03_split_builder.ipynb) · [Аудит](notebooks/02_data_preparation/04_split_audit.ipynb) |
| Обучить Flat MLP, Edge MLP, MPNN или HetGAT | [Обучение](notebooks/03_models/03_training.ipynb) · [Оценка](notebooks/03_models/04_evaluation.ipynb) |
| Сравнить варианты модели и продолжить прерванный расчёт | [Эксперименты](notebooks/04_experiments/06_persistent_experiment.ipynb) |

### Перенос на другой компьютер

Клон содержит программу и примеры. Для **нового** исследования достаточно установить зависимости. Для **продолжения** существующего исследования отдельно перенесите согласованную копию данных, артефактов и реестра после остановки всех процессов записи. Демонстрационные проекты хранятся отдельно.

В [стандартной конфигурации](configs/project/default.json) пути считаются от корня проекта. В рабочем режиме укажите в `ROOT` абсолютный путь к локальному проекту. При необходимости задайте отдельный диск для данных в `configs/project/local.json` по [правилам настройки](docs/specifications/project-opening.md). Этот файл исключён из Git. Буквы дисков в старых технических примерах можно заменить своими.

### Проверка установки

Из корня проекта в PowerShell запустите сквозную проверку ноутбука и тесты. Проверка использует временные данные. Полный набор включает обучение моделей и восстановление после сбоев, поэтому он может занять значительное время.

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 tests\integration\check_experiment_notebook.py
.\.venv\Scripts\python.exe -I -B -X utf8 -m pytest -q
```

При обновлении `main` [GitHub Actions](https://github.com/eugeneDanko/TrafficEqLab/actions/workflows/windows.yml) проверяет установку, перенос проекта и запуск ноутбука. Для полного прогона на Windows выберите **Run workflow**. Тестовые файлы распределяются между шестью заданиями.

[Руководство и примеры Python](GUIDE.md) · [Устройство пакетов](docs/architecture/layout.md) · [Эксперименты](docs/architecture/experiments.md) · [Дорожная карта](docs/architecture/project-roadmap.md)
