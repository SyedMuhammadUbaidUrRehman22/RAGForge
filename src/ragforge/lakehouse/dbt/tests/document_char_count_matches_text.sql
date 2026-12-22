select normalization_id
from {{ source('raw', 'normalized_documents') }}
where length(text) != char_count
