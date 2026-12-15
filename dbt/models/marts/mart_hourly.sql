select
    date_trunc('hour', event_time, 'UTC') as hour_utc,
    run_id,
    entity_id,
    model_version,
    count(*) as events,
    count(*) filter (where is_anomaly) as alerts,
    avg(is_anomaly::int) as anomaly_rate,
    avg(p95_ms) as mean_window_p95_ms,
    count(actual_anomaly) as labeled,
    avg(actual_anomaly::int) filter (where is_anomaly) as precision,
    avg(is_anomaly::int) filter (where actual_anomaly) as recall,
    count(*) filter (where is_anomaly and not actual_anomaly) as false_alarms
from {{ ref('stg_predictions') }}
group by 1, 2, 3, 4
