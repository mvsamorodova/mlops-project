select hour_utc, run_id, entity_id, model_version
from {{ ref('mart_hourly') }}
group by 1, 2, 3, 4
having count(*) > 1 or min(anomaly_rate) < 0 or max(anomaly_rate) > 1
    or sum(alerts) > sum(events) or sum(labeled) > sum(events)
