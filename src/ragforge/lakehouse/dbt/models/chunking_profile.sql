-- A code point is repeated when an earlier chunk of the same set already covers it.
with spans as (
    select
        chunking_fingerprint,
        chunk_set_id,
        token_count,
        end_offset - start_offset as characters,
        start_offset,
        end_offset,
        max(end_offset) over (
            partition by chunk_set_id
            order by start_offset, end_offset
            rows between unbounded preceding and 1 preceding
        ) as covered_to
    from {{ source('raw', 'chunks') }}
)

select
    chunking_fingerprint,
    count(distinct chunk_set_id) as chunk_sets,
    count(*) as chunks,
    cast(sum(token_count) as bigint) as tokens,
    min(token_count) as min_tokens,
    median(token_count) as median_tokens,
    max(token_count) as max_tokens,
    round(
        sum(least(greatest(coalesce(covered_to, start_offset) - start_offset, 0), characters))
        / sum(characters),
        6
    ) as overlap_share
from spans
group by chunking_fingerprint
