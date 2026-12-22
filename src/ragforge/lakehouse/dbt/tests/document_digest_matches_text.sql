select normalization_id
from {{ source('raw', 'normalized_documents') }}
where sha256(text) != text_sha256
