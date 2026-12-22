-- A run and all its attempts count on the UTC day the run started.
with facts as (
    select
        cast(timezone('UTC', run_started_at) as date) as day,
        stage,
        run_id,
        run_status,
        attempt_count,
        attempt_id,
        attempt_status,
        duration_seconds,
        byte_count
    from {{ source('raw', 'pipeline_facts') }}
),

totals as (
    select
        day,
        stage,
        count(distinct run_id) as runs,
        count(distinct run_id) filter (where run_status = 'failed') as failed_runs,
        count(attempt_id) as attempts,
        count(attempt_id) filter (where attempt_status = 'failed') as failed_attempts,
        count(distinct run_id) filter (where attempt_count > 1) as retried_runs,
        median(duration_seconds) as median_duration,
        quantile_cont(duration_seconds, 0.95) as p95_duration,
        cast(coalesce(sum(byte_count), 0) as bigint) as bytes
    from facts
    group by day, stage
)

select
    day,
    stage,
    runs,
    failed_runs,
    attempts,
    failed_attempts,
    retried_runs,
    round(failed_runs / runs, 6) as failure_rate,
    round(median_duration, 6) as median_duration_seconds,
    round(p95_duration, 6) as p95_duration_seconds,
    bytes
from totals
