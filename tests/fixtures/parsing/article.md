---
title: "RAGForge Field Guide"
lang: en-us
author: Data Platform Team
description: How documents move from Bronze to Silver.
tags: [ingestion, parsing]
---

# Field Guide

RAGForge turns *heterogeneous* documents into **retrieval-ready** text.
Wrapped source lines are joined into one paragraph.

## Supported formats

- Markdown with [links](https://example.com) and `inline code`
- HTML pages
  - nested items keep their indentation
- PDF reports

3. Ingest
4. Normalize

> Quarantine beats silent data loss.

```python
def fingerprint(config):
    return sha256(config)
```

| Stage | Output |
| ----- | ------ |
| Bronze | Original bytes |
| Silver | Normalized text |

<div align="center"><img src="logo.png" alt="logo"><p>Built with <b>care</b>.</p></div>

![Architecture diagram](diagram.png)

Line one with a hard break  
line two.

---

Final paragraph with an ﬁ ligature and trailing spaces.   
