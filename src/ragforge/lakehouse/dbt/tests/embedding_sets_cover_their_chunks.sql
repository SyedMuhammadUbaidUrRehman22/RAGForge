-- An embedding set has one row for every chunk of its chunk set, for the same text.
with sets as (
    select distinct embedding_set_id, chunk_set_id
    from {{ source('raw', 'embeddings') }}
),

expected as (
    select s.embedding_set_id, c.chunk_id, c.text_sha256
    from sets as s
    join {{ source('raw', 'chunks') }} as c on c.chunk_set_id = s.chunk_set_id
)

select
    coalesce(e.embedding_set_id, x.embedding_set_id) as embedding_set_id,
    coalesce(e.chunk_id, x.chunk_id) as chunk_id
from {{ source('raw', 'embeddings') }} as e
full outer join expected as x
    on x.embedding_set_id = e.embedding_set_id and x.chunk_id = e.chunk_id
where e.chunk_id is null
    or (x.chunk_id is null and {{ commit_is_complete() }})
    or e.text_sha256 != x.text_sha256
