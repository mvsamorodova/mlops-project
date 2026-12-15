import argparse
import json
import logging
import os
from contextlib import ExitStack
from time import perf_counter

from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic
from prometheus_client import Counter, Gauge, Histogram, start_http_server
from pydantic import ValidationError

from anomaly import db
from anomaly.contracts import Event, Scored
from anomaly.registry import LiveModel

BROKER = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
EVENTS = "anomaly.events"
SCORES = "anomaly.scores"
ERRORS = "anomaly.errors"
log = logging.getLogger(__name__)
processed = Counter("anomaly_processed", "Stream events", ["step", "status"])
latency = Histogram("anomaly_duration_seconds", "Time per message", ["step"])
scores = Histogram("anomaly_score", "Distribution", ["step"], buckets=[i / 20 for i in range(21)])
flagged = Counter("anomaly_flagged", "Flagged observations", ["step"])
lag = Gauge("anomaly_lag", "Messages behind partition end", ["step", "partition"])
loaded = Counter("anomaly_model_loads", "Loaded version", ["version"])


def setup():
    admin = AdminClient({"bootstrap.servers": BROKER})
    existing = admin.list_topics(timeout=15).topics
    topics = [
        NewTopic(name, num_partitions=1, replication_factor=1)
        for name in (EVENTS, SCORES, ERRORS)
        if name not in existing
    ]
    if topics:
        for future in admin.create_topics(topics).values():
            future.result(timeout=20)


def producer():
    return Producer(
        {
            "bootstrap.servers": BROKER,
            "enable.idempotence": True,
            "message.timeout.ms": 10000,
            "linger.ms": 1,
        }
    )


def send(client, topic, key, value):
    pending = []
    client.produce(topic, key=key, value=value, on_delivery=lambda err, msg: pending.append(err))
    while not pending:
        client.poll(0.05)
    if pending[0]:
        raise KafkaException(pending[0])


def process(msg, mode, output, model, conn):
    try:
        if mode == "scorer":
            event = Event.model_validate_json(msg.value() or b"")
            prediction = model.predict(event)
            result = Scored(event=event, prediction=prediction)
            send(output, SCORES, event.event_id, result.model_dump_json())
        else:
            result = Scored.model_validate_json(msg.value() or b"")
            if not db.save(conn, result):
                return "duplicate"
            prediction = result.prediction
    except ValidationError as error:
        detail = {
            "topic": msg.topic(),
            "partition": msg.partition(),
            "offset": msg.offset(),
            "errors": error.errors(include_input=False, include_context=False, include_url=False),
        }
        send(output, ERRORS, msg.key(), json.dumps(detail))
        log.warning("invalid_message %s", detail)
        return "invalid"
    scores.labels(mode).observe(prediction.anomaly_score)
    flagged.labels(mode).inc(int(prediction.is_anomaly))
    log.info(
        "processed step=%s event_id=%s version=%s flag=%s",
        mode,
        prediction.event_id,
        prediction.model_version,
        prediction.is_anomaly,
    )
    return "ok"


def run(mode):
    start_http_server(int(os.getenv("METRICS_PORT", "9101")))
    with ExitStack() as stack:
        model = conn = None
        if mode == "scorer":
            model = LiveModel()
            model.start(lambda version: loaded.labels(version).inc())
            stack.callback(model.stop.set)
        else:
            conn = stack.enter_context(db.connect())
        output = producer()
        consumer = Consumer(
            {
                "bootstrap.servers": BROKER,
                "group.id": f"anomaly-{mode}",
                "enable.auto.commit": False,
                "auto.offset.reset": "earliest",
            }
        )
        stack.callback(consumer.close)
        consumer.subscribe([EVENTS if mode == "scorer" else SCORES])
        while True:
            msg = consumer.poll(1)
            if msg is None:
                continue
            if msg.error():
                raise KafkaException(msg.error())
            started = perf_counter()
            try:
                status = process(msg, mode, output, model, conn)
                consumer.commit(message=msg, asynchronous=False)
                processed.labels(mode, status).inc()
                _, high = consumer.get_watermark_offsets(
                    TopicPartition(msg.topic(), msg.partition()), cached=True
                )
                lag.labels(mode, str(msg.partition())).set(max(0, high - msg.offset() - 1))
            except Exception:
                processed.labels(mode, "failed").inc()
                log.exception("processing_failed offset=%s", msg.offset())
                raise
            finally:
                latency.labels(mode).observe(perf_counter() - started)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["setup", "scorer", "writer"])
    args = parser.parse_args()
    if args.mode == "setup":
        setup()
    else:
        run(args.mode)
