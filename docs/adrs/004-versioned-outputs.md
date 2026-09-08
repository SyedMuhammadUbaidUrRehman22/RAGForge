# ADR-004: Version every processing output

Status: Accepted

## Decision

Every derived record stores its input version and the parser, chunker, schema,
or model version that created it.

## Consequences

Outputs are reproducible and traceable. Configuration changes create new
records rather than silently mutating existing results.
