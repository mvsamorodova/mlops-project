import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

import psycopg
from confluent_kafka import KafkaException
from fastapi import FastAPI, HTTPException, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import AwareDatetime, BaseModel, Field

from anomaly import db, stream
from anomaly.contracts import Event, Label, Prediction
from anomaly.registry import LiveModel

logging.basicConfig(level=logging.INFO)
model = LiveModel()
duration = Histogram("anomaly_http_score_seconds", "Synchronous prediction time")
submitted = Counter("anomaly_events_submitted", "Accepted observations")


@asynccontextmanager
async def lifespan(app):
    model.start(lambda version: stream.loaded.labels(version).inc())
    app.state.producer = stream.producer()
    yield
    model.stop.set()
    app.state.producer.flush(5)


app = FastAPI(title="Anomaly Detector", version="1.0", lifespan=lifespan)


class HistoryRow(BaseModel):
    event_id: str
    run_id: str
    entity_id: str
    event_time: datetime
    count: int
    rate: float
    p95_ms: float
    anomaly_score: float
    threshold: float
    is_anomaly: bool
    model_version: str
    stored_at: datetime
    actual_anomaly: bool | None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if model.current is None:
        raise HTTPException(503, "Model unavailable")
    try:
        with db.connect() as conn:
            conn.execute("SELECT 1 FROM predictions LIMIT 1")
        topics = app.state.producer.list_topics(timeout=3).topics
        if not {stream.EVENTS, stream.SCORES, stream.ERRORS}.issubset(topics):
            raise HTTPException(503, "Topics not initialized")
    except (psycopg.Error, KafkaException) as error:
        raise HTTPException(503, "Storage or broker unavailable") from error
    return {"status": "ready", "model_version": model.current[1]}


@app.post("/score", summary="Проверить модель без записи в историю")
def score(event: Event) -> Prediction:
    with duration.time():
        return model.predict(event)


@app.post("/events", status_code=202, summary="Отправить наблюдение в Kafka")
def enqueue(event: Event):
    try:
        stream.send(app.state.producer, stream.EVENTS, event.event_id, event.model_dump_json())
        submitted.inc()
    except (KafkaException, BufferError) as error:
        raise HTTPException(503, "Delivery failed") from error
    return {"event_id": event.event_id, "run_id": event.run_id}


@app.post("/labels", summary="Сохранить эталонные метки симулятора")
def labels(items: Annotated[list[Label], Field(min_length=1, max_length=1000)]):
    with db.connect() as conn, conn.cursor() as cur:
        cur.executemany(db.INSERT_LABEL, [(item.event_id, item.is_anomaly) for item in items])
    return {"received": len(items)}


@app.get("/predictions", summary="История результатов Kafka")
def predictions(
    run_id: str | None = None,
    entity_id: str | None = None,
    model_version: str | None = None,
    is_anomaly: bool | None = None,
    since: AwareDatetime | None = None,
    until: AwareDatetime | None = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> list[HistoryRow]:
    if since and until and since >= until:
        raise HTTPException(422, "since must precede until")
    return db.history(
        dict(
            run_id=run_id,
            entity_id=entity_id,
            model_version=model_version,
            is_anomaly=is_anomaly,
            since=since,
            until=until,
        ),
        limit,
        offset,
    )


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
