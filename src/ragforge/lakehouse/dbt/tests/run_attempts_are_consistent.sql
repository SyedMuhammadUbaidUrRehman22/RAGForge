-- Attempts are numbered 1..attempt_count and only the last can have succeeded. A run without
-- an attempt has one row, with number 0.
select run_id
from {{ source('raw', 'pipeline_facts') }}
group by run_id
having min(attempt_count) != max(attempt_count)
    or count(*) != greatest(max(attempt_count), 1)
    or count(attempt_id) != max(attempt_count)
    or count(distinct attempt_number) != count(*)
    or min(attempt_number) != least(max(attempt_count), 1)
    or max(attempt_number) != max(attempt_count)
    or count(*) filter (
        where attempt_status = 'succeeded' and attempt_number < attempt_count
    ) > 0
