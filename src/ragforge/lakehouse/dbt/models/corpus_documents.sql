with silver as (
    select
        version_id, title, language, char_count, word_count,
        row_number() over (
            partition by version_id order by created_at desc, normalization_id desc
        ) as recency
    from {{ source('raw', 'normalized_documents') }}
),

sets as (
    select
        version_id,
        count(*) as chunk_sets,
        bool_or(len(lexical_analyzers) > 0) as has_lexical_index,
        bool_or(len(embedding_model_ids) > 0) as has_embeddings
    from {{ source('raw', 'corpus_sets') }}
    group by version_id
)

select
    d.document_id,
    d.source,
    d.source_uri,
    d.current_version_id as version_id,
    n.title,
    n.language,
    n.char_count as characters,
    n.word_count as words,
    coalesce(s.chunk_sets, 0) as chunk_sets,
    coalesce(s.has_lexical_index, false) as has_lexical_index,
    coalesce(s.has_embeddings, false) as has_embeddings
from {{ source('raw', 'documents') }} as d
left join silver as n on n.version_id = d.current_version_id and n.recency = 1
left join sets as s on s.version_id = d.current_version_id
where d.lifecycle_state = 'active'
