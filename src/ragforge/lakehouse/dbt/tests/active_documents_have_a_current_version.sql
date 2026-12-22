select document_id
from {{ source('raw', 'documents') }}
where lifecycle_state = 'active'
    and (current_version_id is null or content_sha256 is null)
