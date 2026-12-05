# Customer Churn ML Benchmark — Воспроизводимый CLI-пайплайн оценки и сравнения моделей

Автономный и воспроизводимый Python CLI-проект для бинарной классификации оттока клиентов (**Customer Churn Prediction**) на табличных данных с двумя независимыми CI/CD-процессами на GitHub Actions (`Quality CI` и `Project CI`).

Проект создан с нуля в рамках итогового задания **AI Engineering Lab 2026** (исходные учебные заготовки шаблона `src/starter.py`, `src/project_demo.py` и `.gitverse/` удалены и заменены самостоятельным ML-проектом и GitHub Actions workflows; документы постановки в `TASK.md` и `docs/` сохранены для справки).

---

## Решаемая задача и практическая ценность

При оценке нескольких ML-моделей на табличных данных типовые ошибки — утечка данных (`data leakage`) при заполнении пропусков и масштабировании, невалидированные входные CSV, невоспроизводимые разбиения и выбор модели без статистического сравнения с простым baseline.

Данный проект решает эти проблемы за счёт:
- **строгого контракта входных данных** (`src/churn_ml/validation.py`, `src/churn_ml/config.py`): проверка наличия файла, непустоты, обязательных колонок, типов числовых/категориальных признаков, допустимости бинарного таргета `{0, 1}`, диапазонов параметров эксперимента и расчёт сводки пропусков;
- **отсутствия утечки данных** (`src/churn_ml/pipeline.py`): весь препроцессинг (медианная/модальная импутация, стандартизация числовых признаков, `OneHotEncoder(handle_unknown="ignore")`) инкапсулирован в `sklearn.compose.ColumnTransformer` и `sklearn.pipeline.Pipeline` и обучается строго внутри train-сплита и фолдов `StratifiedKFold`;
- **сравнения 4 моделей** (`src/churn_ml/evaluate.py`): `DummyClassifier` (baseline) против `LogisticRegression`, `RandomForestClassifier` и `HistGradientBoostingClassifier` с выбором победителя по кросс-валидации, финальной проверкой на отложенной тестовой выборке и **Quality Gate** (порог `min_roc_auc`, отрыв от baseline и парный t-тест по фолдам CV);
- **самодостаточного отчёта** (`src/churn_ml/report.py`): HTML-отчёт `outputs/report.html` с встроенными в `base64` графиками `matplotlib` (ROC-кривые, матрица ошибок лучшей модели, permutation importance признаков), таблицами метрик и качества данных, а также структурированные `outputs/metrics.json` и `outputs/best_model.joblib`.

---

## Структура репозитория

```text
.
├── .github/workflows/
│   ├── 01-quality.yml              # Quality CI (линтер, типизация, схема, ML-тесты)
│   └── 02-project.yml              # Project CI (запуск пайплайна, Step Summary, Artifact, Release)
├── configs/
│   └── experiment.json             # Параметры split, StratifiedKFold, random_seed и quality_gate
├── data/
│   └── customer_churn.csv          # Автономный датасет (1200 строк, без доступа в интернет)
├── docs/                           # Исходные методические документы задания
├── scripts/
│   ├── generate_dataset.py         # Детерминированный генератор data/customer_churn.csv
│   ├── ci_summary.py               # Проверка outputs/ и публикация сводки в $GITHUB_STEP_SUMMARY
│   ├── repo_hygiene.py             # Проверка чистоты отслеживаемых git-файлов
│   └── check_ai_declaration.py     # Проверка корректного заполнения AI_MODELS.md
├── src/churn_ml/
│   ├── __init__.py
│   ├── config.py                   # Загрузка и валидация configs/experiment.json
│   ├── validation.py               # Валидация CSV, схемы, типов, таргета и пропусков
│   ├── pipeline.py                 # ColumnTransformer + Pipeline и 4 модели
│   ├── evaluate.py                 # StratifiedKFold, тест-оценка, permutation importance, quality gate
│   ├── report.py                   # Matplotlib (base64) и генерация outputs/report.html
│   └── cli.py                      # CLI-команды validate и run
├── tests/
│   ├── test_validation.py          # Пустой/битый CSV, отсутствующие колонки, некорректный таргет и конфиг
│   ├── test_pipeline.py            # Изоляция препроцессинга (no leakage) и воспроизводимость по seed
│   ├── test_quality_gate.py        # Превосходство над DummyClassifier и проверка порогов качества
│   └── test_cli_e2e.py             # E2E-тест CLI на срезе данных строго в tmp_path
├── .gitignore                      # Исключает outputs/, *.joblib, .venv/, кэши и .env
├── pyproject.toml                  # Конфигурация пакета, ruff, mypy и pytest
├── requirements.txt                # Runtime-зависимости
├── requirements-dev.txt            # Dev-зависимости (pytest, ruff, mypy, pandas-stubs)
├── AI_MODELS.md                    # Декларация использованных моделей ИИ
└── SUBMISSION.md                   # Навигация по проверкам и реальные ссылки на запуски CI
```

---

## Локальный запуск

Требуется Python 3.11+.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt -r requirements-dev.txt
pip install --no-build-isolation --no-deps -e .
```

### 1. Валидация датасета и конфигурации
```bash
python -m churn_ml.cli validate --data data/customer_churn.csv --config configs/experiment.json
```

### 2. Запуск полного ML-пайплайна
```bash
python -m churn_ml.cli run --config configs/experiment.json --output-dir outputs
```
При необходимости можно переопределить параметры сплита и кросс-валидации из CLI:
```bash
python -m churn_ml.cli run --config configs/experiment.json --cv-folds 5 --test-size 0.2 --output-dir outputs
```
После запуска в каталоге `outputs/` появятся три файла:
- `outputs/report.html` — визуальный отчёт (можно открыть в любом браузере без интернета);
- `outputs/metrics.json` — метрики всех моделей, конфигурация и метаданные запуска;
- `outputs/best_model.joblib` — сохранённый лучший обученный `Pipeline`.

### 3. Локальный запуск всех проверок качества
```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy src
python -m churn_ml.cli validate --data data/customer_churn.csv --config configs/experiment.json
python scripts/repo_hygiene.py
python scripts/check_ai_declaration.py
python -m pytest -v --tb=short
```

---

## Два независимых CI/CD-процесса

### 1. Quality CI (`.github/workflows/01-quality.yml`)
- **Триггеры:** `push` в `main`, `pull_request` в `main`, а также ручной `workflow_dispatch`.
- **Содержательные проверки (без скрытия ошибок, без `|| true` и `continue-on-error`):**
  1. **Линтер и форматирование (`ruff`):** `python -m ruff check .` и `python -m ruff format --check .`.
  2. **Статическая типизация, валидация входа и гигиена:** `python -m mypy src`, `python -m churn_ml.cli validate`, `python scripts/repo_hygiene.py` и `python scripts/check_ai_declaration.py`.
  3. **Функциональные и предметные ML-тесты (`pytest -v --tb=short`):**
     - обработка пустого/битого CSV, отсутствующих колонок, некорректного таргета и невалидного конфига;
     - проверка отсутствия `data leakage` в `ColumnTransformer`/`Pipeline` и безопасная обработка неизвестных категорий;
     - детерминированная воспроизводимость метрик и предсказаний при одном `random_seed`;
     - предметная проверка качества: лучшая модель статистически значимо превосходит `DummyClassifier` и проходит `quality_gate`;
     - end-to-end тест CLI в изолированном `tmp_path` с проверкой `report.html`, `metrics.json` и `best_model.joblib`.

### 2. Project CI (`.github/workflows/02-project.yml`)
- **Триггеры:**
  - `workflow_dispatch` с параметрами `cv_folds` (по умолчанию `"5"`) и `test_size` (по умолчанию `"0.2"`);
  - `push` в `main` с `paths-ignore: ['README.md', 'SUBMISSION.md', 'AI_MODELS.md']` (чтобы финальное заполнение ссылок в документах не перезапускало расчёт).
- **Что делает:** запускает `python -m churn_ml.cli run` с `--git-commit "${{ github.sha }}"`, проверяет непустоту и целостность всех трёх файлов в `outputs/`, публикует таблицу результатов в **GitHub Step Summary**, загружает артефакт через `actions/upload-artifact@v4` и создаёт **GitHub Release** (`ci-report-run-${{ github.run_number }}-${{ github.run_attempt }}`) с прикреплёнными файлами.

---

## Где смотреть результаты Project CI и как проверить их происхождение

1. **GitHub Step Summary:** на странице конкретного запуска `02 - Project CI` во вкладке **Actions** сразу отображается сводная таблица метрик 4 моделей, результат `Quality Gate` и блок метаданных (`git_commit`, `run_timestamp_utc`, `dataset_sha256`, параметры запуска).
2. **Workflow Artifact:** внизу страницы запуска доступен архив `churn-ml-outputs-run-<run_number>-<attempt>` (требует авторизации на GitHub).
3. **GitHub Release (прямое скачивание без авторизации):** на вкладке **Releases** репозитория под тегом `ci-report-run-<run_number>-<attempt>` доступны прямые ссылки на `report.html`, `metrics.json` и `best_model.joblib`.
4. **Проверка подлинности и происхождения:**
   - каталог `outputs/` и файлы `*.joblib` добавлены в [`.gitignore`](.gitignore) и дополнительно контролируются скриптом `scripts/repo_hygiene.py` в Quality CI — в истории Git нет заранее сгенерированных отчётов;
   - внутри `outputs/metrics.json` и `outputs/report.html` зашиты точный `git_commit` (`${{ github.sha }}`), время генерации `run_timestamp_utc` и SHA-256 входного датасета `dataset_sha256`, по которым результат однозначно связывается с коммитом и запуском CI.
