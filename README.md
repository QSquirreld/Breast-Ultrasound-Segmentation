# Breast Ultrasound Tumor Segmentation

Учебный исследовательский прототип (research prototype) для **бинарной семантической сегментации** опухолевых областей на УЗИ-изображениях молочной железы.

- **Задача:** выделение области поражения (класс 1) на фоне (класс 0)
- **Датасет:** [BUSI](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) (Breast Ultrasound Images Dataset)
- **Итоговая модель:** U-Net + ResNet34
- **Назначение:** сравнительный анализ архитектур, эксперименты и демонстрация inference-пайплайна; проект не предназначен для клинического применения

## Disclaimer

```text
Проект не является медицинским диагностическим изделием и не предназначен для самостоятельной постановки диагноза.
```

## Основные возможности

- подготовка и анализ датасета;
- обучение и сравнение нескольких архитектур;
- оценка качества, скорости, размера модели и памяти;
- error analysis;
- threshold tuning;
- postprocessing experiment;
- bootstrap confidence intervals;
- FastAPI inference API;
- SQLite inference history;
- Streamlit demo;
- Docker запуск.

## Итоговые результаты

**Final model:** U-Net + ResNet34

| Метрика | Значение |
| --- | --- |
| Test Dice | 0.8212 |
| Test IoU | 0.6966 |
| Precision | 0.8343 |
| Recall | 0.8084 |
| Pixel Accuracy | 0.9679 |
| Weights size | 93.38 MB |
| Parameters | 24.44M |
| Average inference time | 9.80 ms/image |

**Конфигурация inference:**

- threshold = 0.5
- postprocessing disabled
- input size = 384×384

## Сравнение ролей моделей

| Role | Model | Comment |
| --- | --- | --- |
| Final quality model | U-Net + ResNet34 | Best Dice/IoU and stable behavior on normal images |
| Balanced model | FPN + ResNet18 | Similar quality with smaller model size |
| Low-resource model | LinkNet + MobileNetV2 | Smallest and fastest model with acceptable quality |

## Структура проекта

```text
app/
data/
models/
notebooks/
outputs/
scripts/
tests/
streamlit_app.py
Dockerfile
docker-compose.yml
requirements.txt
README.md
```

| Путь | Описание |
| --- | --- |
| `app/` | FastAPI inference-сервис: загрузка модели, preprocessing, inference, SQLite storage |
| `data/` | Исходный датасет BUSI (`data/raw/`) и тестовые изображения для API (`data/test_samples/`) |
| `models/` | Обученные веса моделей (checkpoints) |
| `notebooks/` | Jupyter-ноутбуки анализа данных, обучения и экспериментов |
| `outputs/` | Артефакты экспериментов, графики, предсказания API и история inference |
| `scripts/` | Вспомогательные скрипты (`smoke_api.py`) |
| `tests/` | Pytest-тесты API, inference и storage |
| `streamlit_app.py` | Streamlit UI для работы с backend API |
| `Dockerfile`, `docker-compose.yml` | Контейнеризация FastAPI-сервиса |

## Установка локально

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Для Linux/macOS:

```bash
source .venv/bin/activate
```

## Запуск FastAPI

```bash
uvicorn app.main:app --reload
```

Интерактивная документация API (Swagger UI):

```text
http://127.0.0.1:8000/docs
```

## API endpoints

| Метод | Endpoint | Описание |
| --- | --- | --- |
| GET | `/health` | Проверка состояния сервиса и текущей конфигурации inference |
| GET | `/model-info` | Метаданные модели и проверка загрузки checkpoint |
| POST | `/predict` | Сегментация одного изображения; сохранение mask, overlay и записи в SQLite |
| POST | `/batch_predict` | Пакетная сегментация нескольких изображений |
| GET | `/stats` | Агрегированная статистика inference и список последних предсказаний |

**Примеры curl:**

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info
curl -X POST http://127.0.0.1:8000/predict -F "file=@data/test_samples/benign_sample.png"
curl -X POST http://127.0.0.1:8000/batch_predict -F "files=@data/test_samples/benign_sample.png" -F "files=@data/test_samples/malignant_sample.png"
curl http://127.0.0.1:8000/stats
```

## Streamlit demo

```bash
streamlit run streamlit_app.py
```

Откроется веб-интерфейс для загрузки изображений и просмотра результатов. **Backend (FastAPI) должен быть запущен отдельно** на `http://127.0.0.1:8000`.

## Smoke test

```bash
python scripts/smoke_api.py
```

Скрипт проверяет `/health`, `/model-info`, `/predict`, `/batch_predict` и `/stats`. **Перед запуском backend должен быть доступен.**

## Docker

```bash
docker compose up --build
```

После старта контейнера:

```bash
python scripts/smoke_api.py
```

## Тесты

```bash
python -m pytest
```

## Артефакты

| Путь | Содержимое |
| --- | --- |
| `outputs/figures/` | Графики и визуализации из экспериментов |
| `outputs/experiments/` | CSV/JSON с метриками, сравнением архитектур, threshold tuning, bootstrap и error analysis |
| `outputs/predictions/` | Бинарные маски и overlay-изображения, сохранённые API |
| `outputs/history/` | SQLite-база `inference_history.sqlite3` с историей inference |

## Ограничения

- небольшой датасет BUSI;
- один основной внешний набор не использовался;
- модель не учитывает клинический контекст (анамнез, возраст, аппарат, протокол сканирования);
- категории normal / benign / malignant используются как исходные группы датасета, но задача решается как **binary segmentation** (фон vs область поражения);
- для практического применения необходимы дополнительные проверки на внешних данных и экспертная валидация.

## Future work

- external validation;
- input size ablation 256/384/512;
- calibration;
- uncertainty estimation;
- improved postprocessing;
- model export ONNX;
- расширение UI.
