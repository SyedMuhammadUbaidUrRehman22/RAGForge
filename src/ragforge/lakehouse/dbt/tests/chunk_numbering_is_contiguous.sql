-- The chunks of a set are numbered 0..n-1.
select chunk_set_id
from {{ source('raw', 'chunks') }}
group by chunk_set_id
having min(chunk_index) != 0
    or max(chunk_index) != count(*) - 1
    or count(distinct chunk_index) != count(*)
