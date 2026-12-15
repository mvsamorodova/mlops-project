import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.rows import dict_row

from anomaly.demo import sample

INSERT_EVENT = """
    INSERT INTO observations VALUES (%s,%s,%s,%s,%s,%s,%s)
    ON CONFLICT (event_id) DO NOTHING
"""
INSERT_LABEL = """
    INSERT INTO labels VALUES (%s,%s)
    ON CONFLICT (event_id) DO UPDATE SET is_anomaly = excluded.is_anomaly
"""


def connect():
    return psycopg.connect(
        os.environ["DATABASE_URL"],
        row_factory=dict_row,
        connect_timeout=4,
        options="-c timezone=UTC",
    )


def fields(e):
    return (
        e.event_id,
        e.run_id,
        e.entity_id,
        e.event_time,
        e.metrics.count,
        e.metrics.rate,
        e.metrics.p95_ms,
    )


def initialize():
    with connect() as conn, conn.cursor() as cur:
        cur.execute(Path(__file__).with_name("schema.sql").read_text())
        if not cur.execute("SELECT 1 FROM observations WHERE run_id='seed-0' LIMIT 1").fetchone():
            start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
            for i in range(5):
                rows = list(sample(start - timedelta(days=5 - i), f"seed-{i}", 42 + i, 1440))
                cur.executemany(INSERT_EVENT, [fields(e) for e, _ in rows])
                cur.executemany(INSERT_LABEL, [(e.event_id, flag) for e, flag in rows])


def save(conn, record):
    event, pred = record.event, record.prediction
    with conn.transaction():
        conn.execute(INSERT_EVENT, fields(event))
        result = conn.execute(
            """
            INSERT INTO predictions (event_id,anomaly_score,threshold,is_anomaly,model_version)
            VALUES (%s,%s,%s,%s,%s) ON CONFLICT (event_id) DO NOTHING
        """,
            (
                event.event_id,
                pred.anomaly_score,
                pred.threshold,
                pred.is_anomaly,
                pred.model_version,
            ),
        )
        return result.rowcount == 1


def training_frame():
    with connect() as conn:
        rows = conn.execute("""
            SELECT o.*, l.is_anomaly AS target FROM observations o
            JOIN labels l USING (event_id)
            ORDER BY event_time DESC, event_id DESC LIMIT 7200
        """).fetchall()
    return pd.DataFrame(rows[::-1])


def history(filters, limit, offset):
    predicates, args = [], []
    columns = {
        "run_id": "o.run_id",
        "entity_id": "o.entity_id",
        "model_version": "p.model_version",
        "is_anomaly": "p.is_anomaly",
        "since": "o.event_time",
        "until": "o.event_time",
    }
    for key, column in columns.items():
        if filters.get(key) is not None:
            op = {"since": ">=", "until": "<"}.get(key, "=")
            predicates.append(f"{column} {op} %s")
            args.append(filters[key])
    clause = " AND ".join(predicates) or "TRUE"
    with connect() as conn:
        return conn.execute(
            f"""
            SELECT o.*, p.anomaly_score, p.threshold, p.is_anomaly, p.model_version,
                   p.stored_at, l.is_anomaly AS actual_anomaly
            FROM observations o JOIN predictions p USING(event_id)
            LEFT JOIN labels l USING(event_id) WHERE {clause}
            ORDER BY o.event_time DESC, o.event_id DESC LIMIT %s OFFSET %s
        """,
            (*args, limit, offset),
        ).fetchall()
