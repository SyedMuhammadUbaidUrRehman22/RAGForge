"""Iceberg tables for analytics, exported from the PostgreSQL control plane (ADR-017).

Data flows one way: PostgreSQL and the Silver artifacts are read, Iceberg is written, and no
pipeline, retrieval, or API code reads a lakehouse table back. Importing this package or its
`ledger` module needs no extra; every other module needs the `lakehouse` extra.
"""
