-- The current corpus is every chunk set of the current version of an active document.
with current_sets as (
    select s.chunk_set_id, s.chunk_count, s.embedding_model_ids
    from {{ source('raw', 'corpus_sets') }} as s
    join {{ source('raw', 'documents') }} as d
        on d.document_id = s.document_id and d.current_version_id = s.version_id
    where d.lifecycle_state = 'active'
),

models as (
    select distinct unnest(embedding_model_ids) as model_id
    from {{ source('raw', 'corpus_sets') }}
),

names as (
    select model_id, any_value(model) as model
    from {{ source('raw', 'embeddings') }}
    group by model_id
),

counts as (
    select
        m.model_id,
        count(c.chunk_set_id) filter (
            where list_contains(c.embedding_model_ids, m.model_id)
        ) as covered_chunk_sets,
        count(c.chunk_set_id) as chunk_sets,
        cast(coalesce(sum(c.chunk_count) filter (
            where list_contains(c.embedding_model_ids, m.model_id)
        ), 0) as bigint) as covered_chunks,
        cast(coalesce(sum(c.chunk_count), 0) as bigint) as chunks
    from models as m
    left join current_sets as c on true
    group by m.model_id
)

select
    counts.model_id,
    names.model,
    counts.covered_chunk_sets,
    counts.chunk_sets,
    counts.covered_chunks,
    counts.chunks,
    round(counts.covered_chunks / nullif(counts.chunks, 0), 6) as covered_share
from counts
left join names on names.model_id = counts.model_id
