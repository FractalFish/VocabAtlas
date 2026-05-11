# backend/services

**Generated:** 2026-05-05

## OVERVIEW
Model provider abstractions and ML algorithms (ModelProvider ABC + lazy load).

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Add model provider | providers/ | Inherit ModelProvider ABC |
| Provider registry | providers/registry.py | Thread-safe registration |
| UMAP vocabulary | vocabulary_umap.py | ADR-008: stable coords |
| Clustering | clustering.py | HDBSCAN wrapper |

## CONVENTIONS
- Lazy loading only (locks per provider)
- Threading locks are per-provider
- Public methods return serializable types

## ANTI-PATTERNS
- **Never instantiate models at import time** (blocks startup, breaks tests)
- **Never hold provider load_lock** while performing long CPU/IO work
- **Never return raw framework tensors** from service layer