"""Streamlit demo client for the Breast Ultrasound Segmentation API."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8001"
PROJECT_ROOT = Path(__file__).resolve().parent
REQUEST_TIMEOUT_SECONDS = 120


def resolve_project_path(path_value: str) -> Path:
    """Resolve API-relative artifact path against the project root."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def fetch_health() -> tuple[dict | None, str | None]:
    """Call GET /health and return payload or an error message."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=10)
    except requests.exceptions.ConnectionError:
        return None, (
            "Backend недоступен. Запустите FastAPI-сервис: "
            "`uvicorn app.main:app --reload`"
        )
    except requests.exceptions.Timeout:
        return None, "Превышено время ожидания ответа от backend (/health)."

    if not response.ok:
        return None, f"Ошибка /health ({response.status_code}): {response.text}"

    return response.json(), None


def fetch_stats(limit: int = 10) -> tuple[dict | None, str | None]:
    """Call GET /stats and return payload or an error message."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/stats",
            params={"limit": limit},
            timeout=30,
        )
    except requests.exceptions.ConnectionError:
        return None, (
            "Backend недоступен. Запустите FastAPI-сервис: "
            "`uvicorn app.main:app --reload`"
        )
    except requests.exceptions.Timeout:
        return None, "Превышено время ожидания ответа от backend (/stats)."

    if not response.ok:
        return None, f"Ошибка /stats ({response.status_code}): {response.text}"

    return response.json(), None


def run_prediction(uploaded_file) -> tuple[dict | None, str | None]:
    """Call POST /predict with an uploaded image file."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict",
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                )
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.ConnectionError:
        return None, (
            "Backend недоступен. Запустите FastAPI-сервис: "
            "`uvicorn app.main:app --reload`"
        )
    except requests.exceptions.Timeout:
        return None, "Превышено время ожидания ответа от backend (/predict)."

    if not response.ok:
        detail = response.text
        try:
            payload = response.json()
            if isinstance(payload.get("detail"), str):
                detail = payload["detail"]
            elif payload.get("detail") is not None:
                detail = str(payload["detail"])
        except ValueError:
            pass
        return None, f"Ошибка предсказания ({response.status_code}): {detail}"

    return response.json(), None


def render_health_block() -> None:
    """Show backend health status and model configuration."""
    st.subheader("Статус backend")

    if st.button("Проверить /health", type="secondary"):
        st.session_state["health_payload"], st.session_state["health_error"] = fetch_health()

    if "health_payload" not in st.session_state:
        st.session_state["health_payload"], st.session_state["health_error"] = fetch_health()

    health_payload = st.session_state.get("health_payload")
    health_error = st.session_state.get("health_error")

    if health_error:
        st.error(health_error)
        return

    if health_payload is None:
        st.warning("Не удалось получить статус backend.")
        return

    status = health_payload.get("status", "unknown")
    if status == "ok":
        st.success(f"Сервис доступен (status: {status})")
    else:
        st.warning(f"Статус сервиса: {status}")

    col1, col2, col3 = st.columns(3)
    col1.metric("model_name", health_payload.get("model_name", "—"))
    col2.metric("input_size", health_payload.get("input_size", "—"))
    col3.metric("threshold", health_payload.get("threshold", "—"))


def render_prediction_block() -> None:
    """Upload an image, run inference, and display results."""
    st.subheader("Предсказание")

    uploaded_file = st.file_uploader(
        "Загрузите УЗИ-изображение",
        type=["png", "jpg", "jpeg", "bmp"],
    )

    if uploaded_file is None:
        st.info("Выберите изображение для запуска сегментации.")
        return

    st.image(uploaded_file, caption="Загруженное изображение", use_container_width=True)

    if not st.button("Run prediction", type="primary"):
        return

    with st.spinner("Выполняется сегментация..."):
        result, error = run_prediction(uploaded_file)

    if error:
        st.error(error)
        return

    if result is None:
        st.error("Не удалось получить результат предсказания.")
        return

    st.success("Предсказание выполнено.")

    overlay_path = resolve_project_path(result["overlay_path"])
    mask_path = resolve_project_path(result["mask_path"])

    show_mask = st.checkbox("Показать binary mask", value=False)

    image_col, overlay_col = st.columns(2)
    with image_col:
        st.image(uploaded_file, caption="Исходное изображение", use_container_width=True)
    with overlay_col:
        if overlay_path.is_file():
            st.image(
                str(overlay_path),
                caption="Overlay",
                use_container_width=True,
            )
        else:
            st.warning(f"Файл overlay не найден: {overlay_path}")

    if show_mask:
        if mask_path.is_file():
            st.image(str(mask_path), caption="Binary mask", use_container_width=True)
        else:
            st.warning(f"Файл маски не найден: {mask_path}")

    st.markdown("**Метаданные предсказания**")
    meta_col1, meta_col2, meta_col3 = st.columns(3)
    meta_col1.metric("prediction_id", result.get("prediction_id", "—"))
    meta_col2.metric("database_id", result.get("database_id", "—"))
    meta_col3.metric("inference_time_ms", f"{result.get('inference_time_ms', 0):.2f}")

    meta_col4, meta_col5, meta_col6 = st.columns(3)
    meta_col4.metric("mask_area_pixels", result.get("mask_area_pixels", "—"))
    meta_col5.metric(
        "mask_area_ratio",
        f"{result.get('mask_area_ratio', 0):.4f}",
    )
    meta_col6.metric(
        "mean_probability_in_mask",
        f"{result.get('mean_probability_in_mask', 0):.4f}",
    )


def render_stats_block() -> None:
    """Show aggregate inference statistics and recent predictions."""
    st.subheader("Статистика inference")

    if st.button("Обновить /stats", type="secondary"):
        st.session_state["stats_payload"], st.session_state["stats_error"] = fetch_stats()

    if "stats_payload" not in st.session_state:
        st.session_state["stats_payload"], st.session_state["stats_error"] = fetch_stats()

    stats_payload = st.session_state.get("stats_payload")
    stats_error = st.session_state.get("stats_error")

    if stats_error:
        st.error(stats_error)
        return

    if stats_payload is None:
        st.warning("Не удалось получить статистику.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("total_predictions", stats_payload.get("total_predictions", 0))
    col2.metric(
        "average_inference_time_ms",
        f"{stats_payload.get('average_inference_time_ms', 0):.2f}",
    )
    col3.metric(
        "average_mask_area_ratio",
        f"{stats_payload.get('average_mask_area_ratio', 0):.4f}",
    )
    last_prediction_at = stats_payload.get("last_prediction_at")
    col4.metric(
        "last_prediction_at",
        last_prediction_at if last_prediction_at else "—",
    )

    recent_predictions = stats_payload.get("recent_predictions", [])
    if not recent_predictions:
        st.info("Записей предсказаний пока нет.")
        return

    table_rows = []
    for record in recent_predictions:
        table_rows.append(
            {
                "id": record.get("id"),
                "prediction_id": record.get("prediction_id"),
                "filename": record.get("filename"),
                "mask_area_pixels": record.get("mask_area_pixels"),
                "mask_area_ratio": record.get("mask_area_ratio"),
                "mean_probability_in_mask": record.get("mean_probability_in_mask"),
                "inference_time_ms": record.get("inference_time_ms"),
                "created_at": record.get("created_at"),
            }
        )

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


def main() -> None:
    """Render the Streamlit demo application."""
    st.set_page_config(
        page_title="Breast Ultrasound Segmentation",
        page_icon="🔬",
        layout="wide",
    )

    st.title("Breast Ultrasound Segmentation Demo")
    st.caption(
        "Research prototype для бинарной семантической сегментации "
        "опухолевых областей на УЗИ-изображениях молочной железы."
    )
    st.warning(
        "Это исследовательский прототип, а не медицинское диагностическое изделие. "
        "Результаты не предназначены для клинического использования."
    )

    render_health_block()
    st.divider()
    render_prediction_block()
    st.divider()
    render_stats_block()


if __name__ == "__main__":
    main()
