-- The reverse is legitimate: history keeps embedding sets that garbage collection removed.
with listed as (
    select chunk_set_id, unnest(embedding_model_ids) as model_id
    from {{ source('raw', 'corpus_sets') }}
)

select l.chunk_set_id, l.model_id
from listed as l
where {{ commit_is_complete() }}
    and not exists (
        select 1
        from {{ source('raw', 'embeddings') }} as e
        where e.chunk_set_id = l.chunk_set_id and e.model_id = l.model_id
    )
