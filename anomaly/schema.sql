CREATE TABLE IF NOT EXISTS observations (
    event_id text PRIMARY KEY,
    run_id text NOT NULL,
    entity_id text NOT NULL,
    event_time timestamptz NOT NULL,
    count integer NOT NULL CHECK (count >= 0),
    rate double precision NOT NULL CHECK (rate BETWEEN 0 AND 1),
    p95_ms double precision NOT NULL CHECK (p95_ms >= 0)
);

CREATE TABLE IF NOT EXISTS predictions (
    event_id text PRIMARY KEY REFERENCES observations,
    anomaly_score double precision NOT NULL,
    threshold double precision NOT NULL,
    is_anomaly boolean NOT NULL,
    model_version text NOT NULL,
    stored_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (is_anomaly = (anomaly_score >= threshold))
);

CREATE TABLE IF NOT EXISTS labels (
    event_id text PRIMARY KEY,
    is_anomaly boolean NOT NULL
);

CREATE INDEX IF NOT EXISTS obs_time ON observations (event_time DESC, event_id DESC);
CREATE INDEX IF NOT EXISTS obs_run ON observations (run_id, event_time DESC);
CREATE INDEX IF NOT EXISTS predictions_version ON predictions (model_version);
CREATE INDEX IF NOT EXISTS predictions_time ON predictions (stored_at DESC);
