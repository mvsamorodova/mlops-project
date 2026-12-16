"""Simulate minute-level observations and inspect scored anomaly history."""

import os
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots


API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
HISTORY = Path(__file__).resolve().parents[1] / "examples/history.json"
SCENARIOS = ("Норма", "Допустимый пик", "Всплеск ошибок", "Длительное отклонение")


@st.cache_data
def example_history():
    frame = pd.read_json(HISTORY)
    frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True)
    return frame.sort_values("event_time").reset_index(drop=True)


def api(method, path, **kwargs):
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=15, **kwargs)
    except requests.RequestException as error:
        raise RuntimeError(f"API недоступен: {error}") from error
    if response.status_code == 422:
        detail = response.json().get("detail", "Ошибка данных")
        if isinstance(detail, list):
            detail = "; ".join(".".join(map(str, item.get("loc", []))) + ": " + item.get("msg", "") for item in detail)
        raise ValueError(f"Ошибка 422: {detail}")
    if response.status_code == 503:
        raise RuntimeError("Сервис временно недоступен. Повторите отправку с тем же event_id.")
    response.raise_for_status()
    return response.json()


def generate(entity_id, scenario, duration, strength, size):
    run_id = "sim-" + uuid4().hex[:12]
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(minutes=size - 1)
    rng = random.Random(run_id)
    events = []
    labels = []
    for index in range(size):
        count = max(0, round(rng.gauss(300, 17)))
        rate = max(0, min(1, rng.gauss(0.02, 0.006)))
        delay = max(0, rng.gauss(350, 28))
        active = size - duration <= index < size and scenario != "Норма"
        if active and scenario == "Допустимый пик":
            count += round(130 * strength)
        elif active and scenario == "Всплеск ошибок":
            rate = min(1, rate + 0.13 * strength)
            delay += 550 * strength
        elif active and scenario == "Длительное отклонение":
            count = max(0, round(count * max(0, 1 - 0.52 * strength)))
            delay += 270 * strength
        event_id = f"{run_id}-{index:03d}"
        events.append({
            "schema_version": 1,
            "event_id": event_id,
            "run_id": run_id,
            "entity_id": entity_id,
            "event_time": (start + timedelta(minutes=index)).isoformat().replace("+00:00", "Z"),
            "metrics": {"count": count, "rate": round(rate, 5), "p95_ms": round(delay, 2)},
        })
        labels.append({"event_id": event_id, "is_anomaly": active and scenario != "Допустимый пик"})
    return run_id, events, labels


def history(filters=None):
    records = []
    for offset in range(0, 5000, 1000):
        page = api("GET", "/predictions", params={**(filters or {}), "limit": 1000, "offset": offset})
        records.extend(page)
        if len(page) < 1000:
            break
    frame = pd.DataFrame(records)
    if not frame.empty:
        frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True)
        frame = frame.sort_values("event_time").reset_index(drop=True)
    return frame


def resend():
    st.session_state["send_now"] = True


def send(events, labels):
    sent = 0
    progress = st.progress(0)
    for event in events:
        api("POST", "/events", json=event)
        sent += 1
        progress.progress(sent / len(events))
    api("POST", "/labels", json=labels)
    progress.empty()
    return sent


def wait_for_history(run_id, expected):
    notice = st.empty()
    deadline = time.monotonic() + 30
    while True:
        frame = history({"run_id": run_id})
        received = frame["event_id"].nunique() if not frame.empty else 0
        if received >= expected:
            notice.success(f"Получено прогнозов: {received} из {expected}")
            return frame
        if time.monotonic() >= deadline:
            notice.warning(f"За 30 с получено прогнозов: {received} из {expected}. Остальные появятся позже — нажмите «Обновить историю».")
            return frame
        notice.info(f"Получено прогнозов: {received} из {expected}")
        time.sleep(1)


def controls(frame, default_run=None):
    selected = frame.copy()
    if selected.empty:
        return selected
    columns = st.columns(5)
    def choose(column, title, values, default=None):
        options = ["Все", *sorted(str(value) for value in values)]
        return column.selectbox(title, options, index=options.index(default) if default in options else 0)
    run = choose(columns[0], "Запуск", selected["run_id"].dropna().unique(), default_run)
    entity = choose(columns[1], "Объект", selected["entity_id"].dropna().unique())
    version = choose(columns[2], "Версия модели", selected["model_version"].dropna().unique())
    flag = columns[3].selectbox("Флаг", ["Все", "Срабатывание", "Нет срабатывания"])
    period = columns[4].selectbox("Период", ["Весь", "1 час", "6 часов", "24 часа"])
    for name, value in (("run_id", run), ("entity_id", entity), ("model_version", version)):
        if value != "Все":
            selected = selected[selected[name].astype(str) == value]
    if flag != "Все":
        selected = selected[selected["is_anomaly"] == (flag == "Срабатывание")]
    if period != "Весь":
        hours = {"1 час": 1, "6 часов": 6, "24 часа": 24}[period]
        selected = selected[selected["event_time"] >= selected["event_time"].max() - pd.Timedelta(hours=hours)]
    return selected


def show_results(frame):
    if frame.empty:
        st.info("По выбранным условиям записей нет.")
        return
    total = len(frame)
    flagged = int(frame["is_anomaly"].sum())
    labeled = frame.dropna(subset=["actual_anomaly"])
    columns = st.columns(3)
    columns[0].metric("Наблюдения", total)
    columns[1].metric("Срабатывания", flagged)
    columns[2].metric("Доля срабатываний", f"{flagged / total:.1%}")

    chart = go.Figure()
    chart.add_trace(go.Scatter(x=frame["event_time"], y=frame["anomaly_score"], mode="lines", name="Оценка"))
    chart.add_trace(go.Scatter(x=frame["event_time"], y=frame["threshold"], mode="lines", name="Порог", line={"dash": "dash"}))
    alerts = frame[frame["is_anomaly"]]
    chart.add_trace(go.Scatter(x=alerts["event_time"], y=alerts["anomaly_score"], mode="markers", name="Срабатывание", marker={"color": "#b54733", "size": 8}))
    for _, group in labeled[labeled["actual_anomaly"].astype(bool)].assign(
        interval=lambda data: data["event_time"].diff().gt(pd.Timedelta(minutes=1)).cumsum()
    ).groupby("interval"):
        chart.add_vrect(x0=group["event_time"].min(), x1=group["event_time"].max() + pd.Timedelta(minutes=1), fillcolor="#f7c37a", opacity=0.18, line_width=0)
    chart.update_layout(title="Оценка модели", height=330, margin={"l": 10, "r": 10, "t": 35, "b": 10}, legend={"orientation": "h"})
    st.plotly_chart(chart, width="stretch")

    metrics = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07)
    for index, (field, title) in enumerate((("count", "Количество"), ("rate", "Доля"), ("p95_ms", "p95, мс")), 1):
        metrics.add_trace(go.Scatter(x=frame["event_time"], y=frame[field], mode="lines", name=title), row=index, col=1)
        metrics.update_yaxes(title_text=title, row=index, col=1)
    metrics.update_layout(height=450, margin={"l": 10, "r": 10, "t": 10, "b": 10}, showlegend=False)
    st.plotly_chart(metrics, width="stretch")
    if not labeled.empty:
        true_positive = int((labeled["is_anomaly"] & labeled["actual_anomaly"]).sum())
        predicted = int(labeled["is_anomaly"].sum())
        actual = int(labeled["actual_anomaly"].sum())
        parts = [f"Размечено: {len(labeled)}"]
        if predicted:
            parts.append(f"Precision: {true_positive / predicted:.2f}")
        if actual:
            parts.append(f"Recall: {true_positive / actual:.2f}")
        st.caption(" · ".join(parts))
    st.dataframe(frame.sort_values("event_time", ascending=False), width="stretch", hide_index=True)


st.set_page_config(page_title="Детекция аномалий", layout="wide")
st.title("Детекция аномалий")
source = st.radio("Источник", ["Пример", "API"], horizontal=True)
if source == "Пример":
    show_results(controls(example_history()))
else:
    left, right, duration_column, strength_column, size_column = st.columns(5)
    entity = left.selectbox("Объект", ["series-1", "series-2"])
    scenario = right.selectbox("Сценарий", SCENARIOS)
    duration = duration_column.number_input("Длительность, мин", 1, 120, 10)
    strength = strength_column.slider("Сила", 0.5, 2.0, 1.0, 0.1)
    size = size_column.number_input("Минут в запуске", 10, 120, 120)
    if st.button("Запустить симуляцию", type="primary"):
        run_id, events, labels = generate(entity, scenario, min(duration, size), strength, size)
        st.session_state["pending"] = {"run_id": run_id, "events": events, "labels": labels}
        resend()
    if st.session_state.pop("send_now", False):
        pending = st.session_state["pending"]
        try:
            sent = send(pending["events"], pending["labels"])
            st.session_state["last_run"] = pending["run_id"]
            del st.session_state["pending"]
            wait_for_history(st.session_state["last_run"], sent)
        except (RuntimeError, ValueError, requests.HTTPError) as error:
            st.error(str(error))
    if "pending" in st.session_state:
        st.warning(f"Запуск {st.session_state['pending']['run_id']} отправлен не полностью.")
        st.button("Повторить отправку с теми же event_id", on_click=resend)
    if st.button("Обновить историю") or "last_run" in st.session_state:
        try:
            show_results(controls(history(), st.session_state.get("last_run")))
        except (RuntimeError, ValueError, requests.HTTPError) as error:
            st.error(str(error))
