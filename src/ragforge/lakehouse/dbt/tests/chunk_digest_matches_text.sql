select chunk_id
from {{ source('raw', 'chunks') }}
where sha256(text) != text_sha256
