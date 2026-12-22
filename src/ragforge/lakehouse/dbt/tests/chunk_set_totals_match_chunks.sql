-- A set's chunks are exported together: all of them, or none while the commit is incomplete.
with totals as (
    select chunk_set_id, count(*) as chunks, sum(token_count) as tokens
    from {{ source('raw', 'chunks') }}
    group by chunk_set_id
)

select s.chunk_set_id
from {{ source('raw', 'corpus_sets') }} as s
left join totals as t on t.chunk_set_id = s.chunk_set_id
where (t.chunk_set_id is null and {{ commit_is_complete() }})
    or t.chunks != s.chunk_count
    or t.tokens != s.token_count
