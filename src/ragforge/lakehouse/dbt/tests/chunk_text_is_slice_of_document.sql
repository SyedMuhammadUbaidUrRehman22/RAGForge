-- A chunk is exactly the code points [start_offset, end_offset) of its Silver text.
select c.chunk_id
from {{ source('raw', 'chunks') }} as c
join {{ source('raw', 'normalized_documents') }} as d
    on d.normalization_id = c.normalization_id
where c.text is distinct from
    substring(d.text, c.start_offset + 1, c.end_offset - c.start_offset)
