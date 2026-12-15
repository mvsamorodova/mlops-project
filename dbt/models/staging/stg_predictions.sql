select
    o.*,
    p.anomaly_score,
    p.threshold,
    p.is_anomaly,
    p.model_version,
    p.stored_at,
    l.is_anomaly as actual_anomaly
from {{ source('raw', 'observations') }} as o
inner join {{ source('raw', 'predictions') }} as p using (event_id)
left join {{ source('raw', 'labels') }} as l using (event_id)
