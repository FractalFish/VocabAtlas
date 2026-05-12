# Plan: Salvage PR #49 Features for Main Branch

**Goal**: Cherry-pick the valuable, empirically-validated features from the rejected PR #49 (`fix/semantic-gap-review`) into `main` without adopting the broken core claim that `last_hidden_states` improves vocabulary clustering.

**Context**: PR #49 claimed switching vocabulary UMAP from `input_embeddings` to `last_hidden_states` would improve clustering. Empirical testing proved this false — GPT-2 single-token hidden states at position 0 collapse into one giant cluster (42K/50K tokens, cosine similarity 0.984). However, several architectural improvements from the PR are worth keeping.

**Constraints**:
- Vocabulary UMAP stays on `input_embeddings` (default)
- Do NOT auto-select `last_hidden_states` for HuggingFace
- All changes must be backward-compatible
- Tests must pass
- Frontend must build

---

## Tasks

- [ ] Add `trajectory_embedding_space` class attribute to `ModelProvider` base and all concrete providers
  - [ ] Define `trajectory_embedding_space: str = "input_embeddings"` in `ModelProvider`
  - [ ] Override to `"last_hidden_states"` in `HuggingFaceProvider`
  - [ ] Add tests: verify base class default, verify HuggingFace override
  
- [ ] Update `HuggingFaceProvider.get_vocab_hidden_states()` to return `(token_texts, token_ids, embeddings_np)` tuple
  - [ ] Change return type from `Dict[str, List[float]]` to `Tuple[List[str], List[int], np.ndarray]`
  - [ ] Ensure real tokenizer IDs are preserved in VocabularyToken.id
  - [ ] Add/update test in `test_huggingface.py`
  
- [ ] Add embedding space cache isolation to `VocabularyUMAPService`
  - [ ] Add optional `embedding_space` parameter to `_compute_model_hash()`
  - [ ] Store `embedding_space` in `VocabularyCache` dataclass
  - [ ] Save/load `embedding_space` in cache files
  - [ ] Default to `"input_embeddings"` for backward compatibility
  - [ ] Add tests for cache hash isolation, round-trip persistence
  
- [ ] Add `force_refit` parameter to vocabulary positions API
  - [ ] Add `force_refit: bool = False` query param to `GET /api/vocabulary/positions`
  - [ ] When true, skip cache and re-fit UMAP
  - [ ] Add API test for force_refit behavior
  
- [ ] Add mismatch warning banner to frontend
  - [ ] Backend: log warning when `trajectory_embedding_space != vocab_cache.embedding_space`
  - [ ] Frontend: display yellow warning banner with "Refit" button when mismatch detected
  - [ ] Wire `forceRefit` through `App.tsx` → `ControlPanel.tsx` → API call
  - [ ] Add CSS for warning banner styling
  
- [ ] (Optional) Add `bos_prefix` parameter to `get_vocab_hidden_states()`
  - [ ] When `bos_prefix=True`, run `[BOS, token]` through model instead of isolated `token`
  - [ ] Token sits at position 1 instead of position 0 — may produce more varied hidden states
  - [ ] Cache under separate key (`"last_hidden_states_bos"`)
  - [ ] Add test for BOS-prefix path
  
- [ ] Run full test suite
  - [ ] Backend: `pytest tests/ -v`
  - [ ] Frontend: `npx vitest run`
  - [ ] Verify no pre-existing failures worsened
  
- [ ] Clean up orphaned UMAP cache files from PR branch experiments
  - [ ] `docker volume rm latent_lens_umap-cache` to remove stale caches
  - [ ] Fresh caches will be created on next vocabulary load

## Anti-patterns to avoid

- Do NOT change vocabulary UMAP default from `input_embeddings`
- Do NOT auto-select `last_hidden_states` for HuggingFace
- Do NOT suppress type errors with `as any` or `@ts-ignore`
- Do NOT delete failing tests
