{#- Words as `count_words` of the exporter counts them: Python's `str.split()`. -#}
{% macro word_count(column) -%}
    len(regexp_extract_all({{ column }}, '[^{{ var("whitespace") }}]+'))
{%- endmacro %}
