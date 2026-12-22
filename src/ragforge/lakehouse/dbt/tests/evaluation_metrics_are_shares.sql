select evaluation_run_id, example_id
from {{ source('raw', 'evaluation_results') }}
where recall not between 0 and 1
    or precision not between 0 and 1
    or mrr not between 0 and 1
    or ndcg not between 0 and 1
    or document_recall not between 0 and 1
    or document_mrr not between 0 and 1
