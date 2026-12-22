-- Ranks are distinct, ascending, and within the cut-off.
select evaluation_run_id, example_id
from {{ source('raw', 'evaluation_results') }}
where relevant_ranks != list_sort(list_distinct(relevant_ranks))
    or list_min(relevant_ranks) < 1
    or list_max(relevant_ranks) > k
