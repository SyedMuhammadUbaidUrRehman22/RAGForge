{#- True when the loaded commit had exported everything, so no history table lags behind. -#}
{% macro commit_is_complete() -%}
    (select complete from {{ source('raw', 'lakehouse_commit') }})
{%- endmacro %}
