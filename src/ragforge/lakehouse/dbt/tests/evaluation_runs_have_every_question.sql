select evaluation_run_id
from {{ source('raw', 'evaluation_results') }}
group by evaluation_run_id
having min(query_count) != max(query_count)
    or count(*) != max(query_count)
