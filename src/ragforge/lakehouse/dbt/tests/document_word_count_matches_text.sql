-- word_count is null until a backfill has derived it for older rows.
select normalization_id
from {{ source('raw', 'normalized_documents') }}
where word_count != {{ word_count('text') }}
