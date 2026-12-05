# Сдача проекта — навигация для преподавателя (по рубрике `docs/RUBRIC.md`)

## 1. Репозиторий и проект

- **Ссылка на репозиторий (GitHub):** https://github.com/Sunrase26/Sunrase_project
- **Название и суть проекта:** **Customer Churn ML Benchmark** — воспроизводимый CLI-пайплайн оценки и сравнения ML-моделей на табличных данных (`data/customer_churn.csv`, 1200 строк) с контролем отсутствия утечки данных (`ColumnTransformer` + `Pipeline`), статистическим quality gate против `DummyClassifier` и генерацией самодостаточного HTML-отчёта (`outputs/report.html`), JSON-метрик (`outputs/metrics.json`) и сериализованной модели (`outputs/best_model.joblib`).
- **Что реально работает:**
  - CLI `python -m churn_ml.cli validate` — валидирует конфиг (`configs/experiment.json`) и входной CSV (наличие файла, непустота, обязательные колонки, числовые/категориальные типы, бинарный таргет `{0, 1}`, достаточность классов для стратификации, сводка пропусков).
  - CLI `python -m churn_ml.cli run` — выполняет стратифицированный train/test сплит, `StratifiedKFold` кросс-валидацию 4 моделей (`DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`), проверку `quality_gate`, расчёт permutation importance и генерацию `outputs/report.html`, `outputs/metrics.json`, `outputs/best_model.joblib`.
- **Что создано в рамках этого задания:** весь пакет `src/churn_ml/`, детерминированный генератор датасета `scripts/generate_dataset.py` и `data/customer_churn.csv`, конфигурация `configs/experiment.json`, скрипт CI-сводки `scripts/ci_summary.py`, тестовый набор `tests/` (4 модуля, 12 тестов), два независимых GitHub Actions workflow (`01-quality.yml`, `02-project.yml`), документация `README.md`, `AI_MODELS.md` и `SUBMISSION.md`.
- **Использование старого проекта:** не применимо (проект создан с нуля на базе пустого шаблона; демонстрационные заготовки шаблона удалены).

---

## 2. Quality CI — проверка качества

- **Ссылка на файл workflow:** https://github.com/Sunrase26/Sunrase_project/blob/main/.github/workflows/01-quality.yml
- **Список всех запусков Quality CI (верхний запуск соответствует финальному коммиту):** https://github.com/Sunrase26/Sunrase_project/actions/workflows/01-quality.yml
- **Ссылка на успешный запуск на коммите с основным кодом (`27355a3`):** https://github.com/Sunrase26/Sunrase_project/actions/runs/47494926094
- **Триггеры:** `push` в `main`, `pull_request` в `main`, `workflow_dispatch`.
- **Что проверяется и почему это важно для проекта (3 группы проверок, без скрытия ошибок):**
  1. **Статический анализ и форматирование (`ruff check .`, `ruff format --check .`):** гарантирует единый стиль, корректность импортов и отсутствие неиспользуемого кода/типовых ошибок во всех модулях `src/`, `tests/` и `scripts/`.
  2. **Статическая типизация, проверка входного контракта и гигиена репозитория (`mypy src`, `churn_ml.cli validate`, `scripts/repo_hygiene.py`, `scripts/check_ai_declaration.py`):** проверяет аннотации типов в `src/churn_ml`, валидность реального датасета `data/customer_churn.csv` и `configs/experiment.json`, отсутствие `outputs/`/секретов в git и корректность `AI_MODELS.md`.
  3. **Функциональные и предметные ML-тесты (`pytest -v --tb=short`):** проверяет обработку пустых/битых CSV и пропущенных колонок, изоляцию препроцессинга от утечки данных (fit статистики только на train), воспроизводимость при одинаковом `random_seed`, статистически значимое превосходство лучшей модели над `DummyClassifier` и прохождение `quality_gate`, а также E2E-работу CLI с проверкой структуры `report.html`, `metrics.json` и `best_model.joblib`.
- **Где в журнале видно, как выполнялись проверки и какие результаты получены:** каждый шаг в логе `01 - Quality CI` явно печатает `[QUALITY] Checking: ...`, выполняемую команду, построчный вывод инструмента (`All checks passed!`, `Success: no issues found in 7 source files`, `[VALIDATION OK]`, `12 passed in 10.80s`) и итоговый `[QUALITY] Result: PASS`.
- **Реакция на замечания (если возникали):** при локальном предпусковом прогоне Quality CI до коммита `27355a3` линтер `ruff` выявил 3 замечания по импортам (неотсортированные импорты в шаблонных скриптах `scripts/check_ai_declaration.py` и `scripts/repo_hygiene.py`, а также неиспользуемый импорт `pandas` в `tests/test_pipeline.py`) и 5 файлов с отклонениями форматирования; все замечания были устранены через `ruff check --fix` и `ruff format` до публикации. На GitHub Actions запуск Quality CI (`47494926094`) прошёл все проверки сразу без падений; искусственные ошибки не создавались.

---

## 3. Project CI — полезное действие

- **Ссылка на файл workflow:** https://github.com/Sunrase26/Sunrase_project/blob/main/.github/workflows/02-project.yml
- **Список запусков Project CI:** https://github.com/Sunrase26/Sunrase_project/actions/workflows/02-project.yml
- **Как запускается и что использует на входе:**
  - Запускается через `workflow_dispatch` (с настраиваемыми параметрами `cv_folds` и `test_size`) и автоматически при `push` в `main` (с `paths-ignore: ['README.md', 'SUBMISSION.md', 'AI_MODELS.md']`, поэтому финальное заполнение ссылок в `SUBMISSION.md` не перезапускает расчёт).
  - На входе использует автономный датасет `data/customer_churn.csv` и конфигурацию `configs/experiment.json`.
- **Какая полезная работа выполняется:** запускает `python -m churn_ml.cli run` с передачей `${{ github.sha }}`, обучает и сравнивает 4 модели (`DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`), выбирает лучшую (`LogisticRegression`, CV ROC-AUC `0.8486 ± 0.0240`, Test ROC-AUC `0.9064`, margin over Dummy `+0.4064`, `p=4.16e-06`), проверяет целостность трёх файлов в `outputs/`, публикует сводную таблицу метрик в `$GITHUB_STEP_SUMMARY`, загружает артефакт через `actions/upload-artifact@v4` и создаёт GitHub Release.
- **Ссылка на успешный запуск:** https://github.com/Sunrase26/Sunrase_project/actions/runs/47494926180
- **Ссылка на Workflow Artifact:** https://github.com/Sunrase26/Sunrase_project/actions/runs/47494926180/artifacts/15921364143
- **Ссылка на GitHub Release (доступен без авторизации):** https://github.com/Sunrase26/Sunrase_project/releases/tag/ci-report-run-1-1
  - Прямая загрузка `report.html`: https://github.com/Sunrase26/Sunrase_project/releases/download/ci-report-run-1-1/report.html
  - Прямая загрузка `metrics.json`: https://github.com/Sunrase26/Sunrase_project/releases/download/ci-report-run-1-1/metrics.json
  - Прямая загрузка `best_model.joblib`: https://github.com/Sunrase26/Sunrase_project/releases/download/ci-report-run-1-1/best_model.joblib
- **Где увидеть результат, созданный CI, а не просто лог:**
  1. На странице запуска Project CI (`47494926180`) в блоке **Summary** (`$GITHUB_STEP_SUMMARY`) — таблица сравнения моделей, quality gate и метаданные.
  2. В секции **Artifacts** на странице запуска (`churn-ml-outputs-run-1-1`).
  3. На странице **Releases** (`ci-report-run-1-1`) — прямые файлы `report.html`, `metrics.json`, `best_model.joblib`, доступные без авторизации на GitHub.
  4. Подлинность происхождения подтверждается тем, что `outputs/` исключён в `.gitignore`, а внутри `metrics.json` и `report.html` зафиксированы `git_commit=27355a3eb9950aa45ca59f496fbbf180e7773315`, `run_timestamp_utc=2026-12-05T07:37:14Z` и `dataset_sha256=041a0cbee5d40a015f624b4163e939617212c2a9c1f139432273db275c909b77`.

---

## 4. Декларация моделей ИИ

- **Статус:** `ИСПОЛЬЗОВАЛ`
- **Ссылка на заполненный документ:** https://github.com/Sunrase26/Sunrase_project/blob/main/AI_MODELS.md

---

## 5. Остаточные ограничения

- Используется детерминированный синтетический датасет (`data/customer_churn.csv`, генерируется скриптом `scripts/generate_dataset.py` с `seed=42`) для полной автономности и отсутствия зависимости от внешних источников данных в CI; при подключении нового реального CSV необходимо обновить список признаков и пороги в `configs/experiment.json`.
