# Сдача проекта — навигация для преподавателя (по рубрике `docs/RUBRIC.md`)

## 1. Репозиторий и проект

- **Ссылка на репозиторий (GitHub):** https://github.com/Sunrase26/Sunrase_project
- **Название и суть проекта:** **Customer Churn ML Benchmark** — воспроизводимый CLI-пайплайн оценки и сравнения ML-моделей на табличных данных (`data/customer_churn.csv`, 1200 строк) с контролем отсутствия утечки данных (`ColumnTransformer` + `Pipeline`), статистическим quality gate против `DummyClassifier` и генерацией самодостаточного HTML-отчёта (`outputs/report.html`), JSON-метрик (`outputs/metrics.json`) и сериализованной модели (`outputs/best_model.joblib`).
- **Что реально работает:**
  - CLI `python -m churn_ml.cli validate` — валидирует конфиг (`configs/experiment.json`) и входной CSV (наличие файла, непустота, обязательные колонки, числовые/категориальные типы, бинарный таргет `{0, 1}`, достаточность классов для стратификации, сводка пропусков).
  - CLI `python -m churn_ml.cli run` — выполняет стратифицированный train/test сплит, `StratifiedKFold` кросс-валидацию 4 моделей (`DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`), проверку `quality_gate`, расчёт permutation importance и генерацию `outputs/report.html`, `outputs/metrics.json`, `outputs/best_model.joblib`.
- **Что создано в рамках этого задания:** весь пакет `src/churn_ml/`, детерминированный генератор датасета `scripts/generate_dataset.py` и `data/customer_churn.csv`, конфигурация `configs/experiment.json`, скрипт CI-сводки `scripts/ci_summary.py`, тестовый набор `tests/` (4 модуля), два независимых GitHub Actions workflow (`01-quality.yml`, `02-project.yml`), документация `README.md`, `AI_MODELS.md` и `SUBMISSION.md`.
- **Использование старого проекта:** не применимо (проект создан с нуля на базе пустого шаблона; демонстрационные заготовки шаблона удалены).

---

## 2. Quality CI — проверка качества

- **Ссылка на workflow:** TODO_QUALITY_WORKFLOW_URL
- **Ссылка на успешный запуск на актуальном коммите:** TODO_QUALITY_FINAL_RUN_URL
- **Триггеры:** `push` в `main`, `pull_request` в `main`, `workflow_dispatch`.
- **Что проверяется и почему это важно для проекта (3 группы проверок, без скрытия ошибок):**
  1. **Статический анализ и форматирование (`ruff check .`, `ruff format --check .`):** гарантирует единый стиль, корректность импортов и отсутствие типовых ошибок/неиспользуемого кода во всех модулях `src/`, `tests/` и `scripts/`.
  2. **Статическая типизация, проверка входного контракта и гигиена репозитория (`mypy src`, `churn_ml.cli validate`, `scripts/repo_hygiene.py`, `scripts/check_ai_declaration.py`):** проверяет аннотации типов в `src/churn_ml`, валидность реального датасета `data/customer_churn.csv` и `configs/experiment.json`, отсутствие `outputs/`/секретов в git и корректность `AI_MODELS.md`.
  3. **Функциональные и предметные ML-тесты (`pytest -v --tb=short`):** проверяет обработку пустых/битых CSV и пропущенных колонок, изоляцию препроцессинга от утечки данных (fit статистики только на train), воспроизводимость при одинаковом `random_seed`, статистически значимое превосходство лучшей модели над `DummyClassifier` и прохождение `quality_gate`, а также E2E-работу CLI с проверкой структуры `report.html`, `metrics.json` и `best_model.joblib`.
- **Где в журнале видно, как выполнялись проверки и какие результаты получены:** каждый шаг в логе `01 - Quality CI` явно печатает теги `[QUALITY] Checking: ...`, выполняемую команду, построчный вывод инструмента (`ruff`, `mypy`, `validate`, `pytest -v --tb=short`) и итоговый `[QUALITY] Result: PASS`.
- **Реакция на замечания (если возникали):** TODO_QUALITY_REACTIONS

---

## 3. Project CI — полезное действие

- **Ссылка на workflow:** TODO_PROJECT_WORKFLOW_URL
- **Как запускается и что использует на входе:**
  - Запускается через `workflow_dispatch` (с настраиваемыми параметрами `cv_folds` и `test_size`) и автоматически при `push` в `main` (с `paths-ignore: ['README.md', 'SUBMISSION.md', 'AI_MODELS.md']`).
  - На входе использует автономный датасет `data/customer_churn.csv` и конфигурацию `configs/experiment.json`.
- **Какая полезная работа выполняется:** запускает `python -m churn_ml.cli run` с передачей `${{ github.sha }}`, обучает и сравнивает 4 модели, выбирает лучшую, проверяет целостность трёх файлов в `outputs/`, формирует таблицу метрик в `$GITHUB_STEP_SUMMARY`, загружает артефакт `actions/upload-artifact@v4` и публикует файлы в GitHub Release.
- **Ссылка на успешный запуск:** TODO_PROJECT_RUN_URL
- **Ссылка на GitHub Release (доступен без авторизации для скачивания `report.html`, `metrics.json`, `best_model.joblib`):** TODO_PROJECT_RELEASE_URL
- **Где увидеть результат, созданный CI, а не просто лог:**
  1. На странице запуска Project CI в блоке **Summary** (`$GITHUB_STEP_SUMMARY`) — таблица сравнения моделей, quality gate и метаданные.
  2. Во вкладке **Artifacts** внизу страницы запуска (`churn-ml-outputs-run-...`).
  3. На странице **Releases** (ссылка выше) — прямые файлы `report.html`, `metrics.json`, `best_model.joblib`.
  4. Подлинность происхождения подтверждается тем, что `outputs/` исключён в `.gitignore`, а внутри `metrics.json` и `report.html` зафиксированы `git_commit`, `run_timestamp_utc` и `dataset_sha256`.

---

## 4. Декларация моделей ИИ

- **Статус:** `ИСПОЛЬЗОВАЛ`
- **Ссылка на заполненный документ:** [AI_MODELS.md](https://github.com/Sunrase26/Sunrase_project/blob/main/AI_MODELS.md)

---

## 5. Остаточные ограничения

- Используется детерминированный синтетический датасет (`data/customer_churn.csv`, генерируется скриптом `scripts/generate_dataset.py` с `seed=42`) для полной автономности и отсутствия зависимости от внешних источников данных в CI; при подключении нового реального CSV необходимо обновить список признаков и пороги в `configs/experiment.json`.
