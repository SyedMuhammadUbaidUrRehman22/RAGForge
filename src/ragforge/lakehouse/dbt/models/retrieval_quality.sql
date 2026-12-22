-- Runs are comparable when they share the questions, the configuration, and the cut-off k.
with runs as (
    select
        evaluation_run_id,
        dataset,
        dataset_sha256,
        configuration_fingerprint,
        method,
        reranker,
        model,
        configuration,
        corpus_sha256,
        k,
        query_count,
        unanswerable,
        evaluated_at,
        round(avg(recall), 6) as recall,
        round(avg(precision), 6) as precision,
        round(avg(mrr), 6) as mrr,
        round(avg(ndcg), 6) as ndcg,
        round(avg(document_recall), 6) as document_recall,
        round(avg(document_mrr), 6) as document_mrr
    from {{ source('raw', 'evaluation_results') }}
    group by all
)

select
    *,
    lag(evaluation_run_id) over previous as previous_evaluation_run_id,
    round(ndcg - lag(ndcg) over previous, 6) as ndcg_change,
    round(recall - lag(recall) over previous, 6) as recall_change
from runs
window previous as (
    partition by dataset_sha256, configuration_fingerprint, k
    order by evaluated_at, evaluation_run_id
)
