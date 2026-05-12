# Plan: Issue #58 — Wire Cluster Assignment into Trajectory Stream

## TL;DR

> **Quick Summary**: Add `cluster_id` to each trajectory step in the SSE generation stream by performing a vocabulary token→cluster lookup. This enables quantitative H2 evaluation (cluster histograms + Jensen-Shannon divergence) in downstream issue #59.
>
> **Deliverables**:
> - `cluster_id: int | None` field in backend `TrajectoryStep` model and SSE stream
> - `clusterId: number | null` in frontend `TrajectoryStep` type, store, and sidebar
> - Backend tests verifying cluster assignment under normal and edge cases
> - Frontend tests for store handling and sidebar rendering
> - Integration test verifying end-to-end SSE cluster_id presence
>
> **Estimated Effort**: Medium (1-2 days)
> **Parallel Execution**: YES — 3 waves
> **Critical Path**: Task 1 → Task 2 → Task 7 → Task 10 (backend chain) and Task 3 → Task 4 → Task 5 → Task 8 (frontend chain), converging at Task 9 (integration)

---

## Context

### Original Request
GitHub issue #58: "Wire cluster assignment into trajectory stream for quantitative H2 evaluation."

### Interview Summary
**Key Decisions**:
- **Approach**: Token-ID lookup (Option A), NOT position-based assignment
  - `cluster_id` = `VocabularyClusterState.labels[token.id]` (O(1) array lookup)
  - Scientifically valid: generated token is a vocabulary item with pre-defined cluster membership
  - Avoids HDBSCAN model persistence and coordinate-space mismatch problems
- **Scope**: Strictly `cluster_id` assignment in stream; NO JSD computation, NO H2 endpoint, NO clustering algorithm changes
- **Quality**: DRY code, sanity checks, scientific correctness aligned with thesis

**Research Findings**:
- Backend `TrajectoryStep` model lacks `cluster_id` field
- Frontend `TrajectoryStep` type lacks `clusterId`
- `VocabularyClusterState` stores `labels` array but no centroids/HDBSCAN model
- Frontend `TrajectorySidebar` already does vocabulary token→cluster lookup (`tokenClusterInfo`)
- `ClusteringService` operates on embeddings, not used for vocabulary clustering
- 2 pre-existing test failures in `test_api.py` (default provider not loaded) — unrelated to this work

### Metis Review
**Identified Gaps** (addressed):
- Architectural mismatch between `ClusteringService` and vocabulary clustering → resolved by choosing token-ID lookup
- Position-based assignment would require HDBSCAN model persistence → avoided
- Edge cases: no cluster state, out-of-bounds token ID, noise label (-1), stale cluster state → included in acceptance criteria
- Scientific validity concern: position-based assignment invalid for `reduce_dimensions` fallback → avoided by token-ID approach

---

## Work Objectives

### Core Objective
Add per-step cluster ID assignment to the generation SSE stream using vocabulary token→cluster lookup, with full frontend integration and test coverage.

### Concrete Deliverables
- `backend/api/models.py`: `TrajectoryStep.cluster_id: Optional[int] = None`
- `backend/api/routes.py`: Generation stream handler reads `VocabularyClusterState.labels[token.id]`
- `backend/tests/`: New test file for cluster assignment logic
- `frontend/src/types/index.ts`: `TrajectoryStep.clusterId: number | null`
- `frontend/src/hooks/useStore.ts`: Preserve `clusterId` in trajectory steps
- `frontend/src/components/TrajectorySidebar.tsx`: Display `clusterId` per step
- `frontend/src/hooks/useStore.test.ts` (or new file): Tests for clusterId handling
- Integration evidence in `.sisyphus/evidence/`

### Definition of Done
- [ ] `curl` to `/api/generate` after vocabulary clustering returns SSE events with `"cluster_id"` field
- [ ] `pytest` passes including new cluster assignment tests
- [ ] `vitest run` passes including new frontend tests
- [ ] Trajectory sidebar displays cluster ID for each step
- [ ] No new pre-existing test failures introduced

### Must Have
- Token-ID lookup: `cluster_id = labels[token.id]` if clustering available and in bounds
- Noise preservation: `-1` labels emitted as `-1`, not remapped to `None` or `0`
- Missing clustering: `cluster_id = None` when `VocabularyClusterState` absent
- Out-of-bounds: `cluster_id = None` when `token.id >= len(labels)`

### Must NOT Have (Guardrails)
- MUST NOT refactor `/vocabulary/cluster` endpoint or `ClusteringService`
- MUST NOT implement JSD computation or H2 endpoint
- MUST NOT change clustering algorithm or parameters
- MUST NOT inline clustering logic in generation handler; use helper function
- MUST NOT claim cluster_id represents trajectory position membership (document as token-based vocabulary lookup)
- MUST NOT add new async loading stages to StatusTracker (cluster lookup is instantaneous)

---

## Verification Strategy (MANDATORY)

> **ZERO HUMAN INTERVENTION** — ALL verification is agent-executed. No exceptions.

### Test Decision
- **Infrastructure exists**: YES
- **Automated tests**: Tests-after (backend tests + frontend tests)
- **Framework**: pytest (backend), vitest (frontend)
- **Agent-Executed QA**: ALWAYS (mandatory for all tasks)

### QA Policy
Every task MUST include agent-executed QA scenarios.
Evidence saved to `.sisyphus/evidence/task-{N}-{scenario-slug}.{ext}`.

- **Backend**: Bash (pytest) — run tests, assert pass/fail counts
- **Frontend**: Bash (vitest) — run tests, assert pass/fail counts
- **Integration**: Bash (curl) — send requests, parse SSE JSON, assert fields
- **UI**: Playwright (playwright skill) — navigate, inspect DOM, screenshot

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Foundation — backend model + routes, frontend types):
├── Task 1: Backend model — add cluster_id to TrajectoryStep
├── Task 2: Backend routes — wire cluster assignment in SSE stream
├── Task 3: Frontend types — add clusterId to TrajectoryStep type
└── Task 4: Frontend store — preserve clusterId in trajectory state

Wave 2 (UI + Tests — parallel after Wave 1):
├── Task 5: Frontend sidebar — display clusterId per step
├── Task 6: Backend tests — test cluster assignment logic
├── Task 7: Frontend tests — test store and sidebar rendering
└── Task 8: Status bar review — verify no new stage needed

Wave 3 (Integration + Final):
├── Task 9: Integration test — end-to-end SSE cluster_id verification
├── Task 10: Regression test — full test suite run
└── Task 11: Code review — DRY, sanity checks, scientific correctness

Wave FINAL (After ALL tasks — 4 parallel reviews):
├── Task F1: Plan compliance audit (oracle)
├── Task F2: Code quality review (unspecified-high)
├── Task F3: Real manual QA (unspecified-high)
└── Task F4: Scope fidelity check (deep)

Critical Path: Task 1 → Task 2 → Task 6 → Task 9
                     Task 3 → Task 4 → Task 5 → Task 7
Parallel Speedup: ~60% faster than sequential
```

### Dependency Matrix

| Task | Blocked By | Blocks |
|------|-----------|--------|
| 1 | — | 2 |
| 2 | 1 | 6, 9 |
| 3 | — | 4 |
| 4 | 3 | 5, 7 |
| 5 | 4 | 7, 9 |
| 6 | 2 | 9, 10 |
| 7 | 4, 5 | 10 |
| 8 | 2, 5 | — |
| 9 | 2, 5, 6 | 10 |
| 10 | 6, 7, 9 | 11, F1-F4 |
| 11 | 10 | F1-F4 |

---

## TODOs

- [x] 1. **Backend Model — Add `cluster_id` to `TrajectoryStep`**

  **What to do**:
  - Edit `backend/api/models.py` — add `cluster_id: Optional[int] = None` to `TrajectoryStep` class (or equivalent `GenerationStepModel`)
  - Ensure field is serializable in Pydantic and included in SSE JSON payload
  - Add field description docstring explaining this is the vocabulary cluster ID of the generated token (token-based lookup, not position-based)

  **Must NOT do**:
  - MUST NOT change any other model fields or break existing serialization
  - MUST NOT add validation that rejects `-1` (noise must be preserved)

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: []
  - Reason: Small, focused Pydantic model change

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 2-4)
  - **Blocks**: Task 2
  - **Blocked By**: None

  **References**:
  - `backend/api/models.py:TrajectoryStep` — existing fields to match pattern
  - `backend/api/models.py:TokenInfoModel` — requires `logit` and `probability` fields for valid construction
  - `backend/services/clustering.py` — understand that `-1` means noise

  **Acceptance Criteria**:
  - [ ] `TrajectoryStep` model has `cluster_id: Optional[int] = None`
  - [ ] Field is included in SSE JSON output
  - [ ] Pydantic serialization works without errors

  **QA Scenarios**:

  ```
  Scenario: Model serialization includes cluster_id
    Tool: Bash (python REPL)
    Steps:
      1. cd backend && python -c "from api.models import TrajectoryStep, TokenInfoModel; tok = TokenInfoModel(id=0, text='test', logit=0.5, probability=0.1); t = TrajectoryStep(step=0, token=tok, top_k_tokens=[], cluster_id=-1); print(t.json())"
    Expected Result: JSON output contains '"cluster_id": -1'
    Evidence: .sisyphus/evidence/task-1-model-serialization.json

  Scenario: Model accepts null cluster_id
    Tool: Bash (python REPL)
    Steps:
      1. python -c "from api.models import TrajectoryStep, TokenInfoModel; tok = TokenInfoModel(id=0, text='test', logit=0.5, probability=0.1); t = TrajectoryStep(step=0, token=tok, top_k_tokens=[]); print(t.json())"
    Expected Result: JSON output contains '"cluster_id": null'
    Evidence: .sisyphus/evidence/task-1-model-null.json
  ```

  **Evidence to Capture**:
  - [ ] task-1-model-serialization.json
  - [ ] task-1-model-null.json

  **Commit**: YES (Wave 1)
  - Message: `feat(#58): add cluster_id to TrajectoryStep model`
  - Files: `backend/api/models.py`

- [x] 2. **Backend Routes — Wire Cluster Assignment in SSE Stream**

  **What to do**:
  - Edit `backend/api/routes.py` — in the generation stream handler (where `TrajectoryStep` objects are constructed and yielded), add cluster ID lookup
  - Create a helper function `_get_cluster_id_for_token(token_id: int) -> int | None` that:
    - Reads `VocabularyClusterState` from the vocabulary service
    - Returns `labels[token_id]` if state exists and `token_id < len(labels)`
    - Returns `None` if state is missing, token_id out of bounds, or any error
  - Call this helper when constructing each `TrajectoryStep` and set `cluster_id`
  - Handle stale cluster state gracefully (optional: log warning if model_hash mismatches)

  **Must NOT do**:
  - MUST NOT inline clustering logic (HDBSCAN, centroid computation) in the stream handler
  - MUST NOT modify `/vocabulary/cluster` endpoint
  - MUST NOT call `ClusteringService` (it operates on embeddings, not used here)
  - MUST NOT add async loading stages to StatusTracker

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: []
  - Reason: Requires understanding SSE stream handler and vocabulary service state access

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 3, 4)
  - **Blocks**: Tasks 6, 9
  - **Blocked By**: Task 1

  **References**:
  - `backend/api/routes.py` — generation stream handler (search for `TrajectoryStep` construction)
  - `backend/services/vocabulary_clustering.py` — `VocabularyClusterState` structure and `get_cluster_state()` accessor
  - `backend/api/models.py:TrajectoryStep` — model to populate

  **Acceptance Criteria**:
  - [ ] Helper function exists and is DRY (single lookup logic)
  - [ ] SSE events contain `cluster_id` field after vocabulary clustering
  - [ ] `cluster_id` is `None` when no clustering has been run
  - [ ] `cluster_id` is `None` for out-of-bounds token IDs
  - [ ] `-1` (noise) is preserved, not remapped

  **QA Scenarios**:

  ```
  Scenario: Generation stream includes cluster_id after clustering
    Tool: Bash (curl + python parse)
    Preconditions: Vocabulary loaded and clustered
    Steps:
      1. POST /api/load-model?provider_name=mock
      2. GET /api/vocabulary/positions?provider_name=mock (triggers UMAP fit)
      3. GET /api/vocabulary/cluster?provider_name=mock (triggers HDBSCAN)
      4. POST /api/generate with JSON body '{"prompt":"hello","max_tokens":3,"model_provider":"mock"}'
      5. Parse SSE events and extract cluster_id fields
    Expected Result: Each SSE event has "cluster_id" key with integer or null value
    Evidence: .sisyphus/evidence/task-2-sse-cluster-id.json

  Scenario: Generation stream has null cluster_id without clustering
    Tool: Bash (curl)
    Preconditions: Model loaded, vocabulary loaded, but NO clustering run
    Steps:
      1. POST /api/load-model?provider_name=mock
      2. GET /api/vocabulary/positions?provider_name=mock (load vocabulary without clustering)
      3. POST /api/generate with JSON body '{"prompt":"hello","max_tokens":3,"model_provider":"mock"}'
      2. Parse SSE events
    Expected Result: "cluster_id": null in all events
    Evidence: .sisyphus/evidence/task-2-sse-no-cluster.json
  ```

  **Evidence to Capture**:
  - [ ] task-2-sse-cluster-id.json
  - [ ] task-2-sse-no-cluster.json

  **Commit**: YES (Wave 1)
  - Message: `feat(#58): wire cluster assignment into generation SSE stream`
  - Files: `backend/api/routes.py`
  - Pre-commit: `pytest tests/ -v`

- [x] 3. **Frontend Types — Add `clusterId` to `TrajectoryStep` Type**

  **What to do**:
  - Edit `frontend/src/types/index.ts` — add `clusterId: number | null` to `TrajectoryStep` interface
  - Ensure the field name matches backend snake_case→camelCase convention (cluster_id → clusterId)

  **Must NOT do**:
  - MUST NOT change other type fields
  - MUST NOT make clusterId required (must be nullable)

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: []
  - Reason: Single-line type addition

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1-2, 4)
  - **Blocks**: Task 4
  - **Blocked By**: None

  **References**:
  - `frontend/src/types/index.ts:TrajectoryStep` — existing interface

  **Acceptance Criteria**:
  - [ ] `TrajectoryStep` interface includes `clusterId: number | null`
  - [ ] TypeScript compilation passes (`tsc --noEmit`)

  **QA Scenarios**:

  ```
  Scenario: TypeScript compilation with new field
    Tool: Bash
    Steps:
      1. cd frontend && npx tsc --noEmit
    Expected Result: No type errors
    Evidence: .sisyphus/evidence/task-3-tsc-pass.txt
  ```

  **Evidence to Capture**:
  - [ ] task-3-tsc-pass.txt

  **Commit**: YES (Wave 1)
  - Message: `feat(#58): add clusterId to TrajectoryStep type`
  - Files: `frontend/src/types/index.ts`

- [x] 4. **Frontend Store — Preserve `clusterId` in Trajectory State**

  **What to do**:
  - Edit `frontend/src/hooks/useStore.ts` — ensure `addTrajectoryStep` action preserves `clusterId` from incoming SSE data
  - Verify the `trajectory` state shape includes steps with `clusterId`
  - If the store normalizes/transforms incoming data, ensure `clusterId` is carried through

  **Must NOT do**:
  - MUST NOT add new loading states or async logic
  - MUST NOT change trajectory step structure beyond adding clusterId

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: []
  - Reason: Store logic update to pass through existing field

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1-3)
  - **Blocks**: Tasks 5, 7
  - **Blocked By**: Task 3

  **References**:
  - `frontend/src/hooks/useStore.ts` — `addTrajectoryStep` action and trajectory state shape
  - `frontend/src/services/api.ts` — how SSE data is parsed and passed to store

  **Acceptance Criteria**:
  - [ ] Store preserves `clusterId` when adding trajectory steps
  - [ ] `trajectory.steps` array contains steps with `clusterId` field

  **QA Scenarios**:

  ```
  Scenario: Store contains clusterId after generation
    Tool: Bash (vitest)
    Steps:
      1. cd frontend && npx vitest run src/hooks/useStore.test.ts
    Expected Result: Tests pass (if existing tests cover addTrajectoryStep)
    Evidence: .sisyphus/evidence/task-4-store-test.txt
  ```

  **Evidence to Capture**:
  - [ ] task-4-store-test.txt

  **Commit**: YES (Wave 1)
  - Message: `feat(#58): preserve clusterId in trajectory store`
  - Files: `frontend/src/hooks/useStore.ts`

- [x] 5. **Frontend Sidebar — Display `clusterId` per Step**

  **What to do**:
  - Edit `frontend/src/components/TrajectorySidebar.tsx` — add cluster ID display for each trajectory step
  - Display cluster label if available from `tokenClusterInfo`, otherwise display raw `clusterId`
  - Preserve existing cluster badge styling; add `clusterId` as supplementary info or primary badge source
  - Consider: should the sidebar show cluster ID from the step's `clusterId` (now in stream) or from vocabulary lookup? Since we're using token-ID lookup, they should match. Use `step.clusterId` as the source of truth.

  **Must NOT do**:
  - MUST NOT remove existing vocabulary cluster lookup entirely (keep as fallback)
  - MUST NOT break existing hover/selection interactions

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
  - **Skills**: []
  - Reason: UI component modification in React

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 6-8)
  - **Blocks**: Tasks 7, 9
  - **Blocked By**: Task 4

  **References**:
  - `frontend/src/components/TrajectorySidebar.tsx` — existing cluster badge rendering (search for `tokenClusterInfo`)
  - `frontend/src/components/TrajectorySidebar.css` — badge styling

  **Acceptance Criteria**:
  - [ ] Each trajectory step shows its `clusterId`
  - [ ] Noise (`-1`) is displayed distinctly (e.g., "noise" label or `-1` with dim styling)
  - [ ] Missing cluster (`null`) shows as "—" or blank, not crash

  **QA Scenarios**:

  ```
  Scenario: Sidebar renders clusterId for each step
    Tool: Playwright (playwright skill)
    Preconditions: App running, model loaded, vocabulary clustered, generation completed
    Steps:
      1. Navigate to http://localhost:5173
      2. Load a model and vocabulary
      3. Run clustering (HDBSCAN)
      4. Generate text (e.g., "hello world")
      5. Open trajectory sidebar
      6. Inspect step rows for cluster ID display
    Expected Result: Each step row shows a cluster ID badge (integer, "noise", or "—")
    Failure Indicators: No cluster badges, blank sidebar, console errors
    Evidence: .sisyphus/evidence/task-5-sidebar-cluster-badges.png

  Scenario: Noise cluster (-1) displayed correctly
    Tool: Playwright
    Preconditions: App with clustered vocabulary containing noise points
    Steps:
      1. Generate text that produces noise-labeled tokens
      2. Inspect sidebar badges
    Expected Result: Noise tokens show "noise" or "-1" badge with distinct styling
    Evidence: .sisyphus/evidence/task-5-noise-badge.png
  ```

  **Evidence to Capture**:
  - [ ] task-5-sidebar-cluster-badges.png
  - [ ] task-5-noise-badge.png

  **Commit**: YES (Wave 2)
  - Message: `feat(#58): display clusterId per step in trajectory sidebar`
  - Files: `frontend/src/components/TrajectorySidebar.tsx`

- [x] 6. **Backend Tests — Test Cluster Assignment Logic**

  **What to do**:
  - Create `backend/tests/test_generation_cluster.py` (or add to existing test file)
  - Write tests for `_get_cluster_id_for_token` helper (or equivalent function from Task 2)
  - Test cases:
    1. Normal case: `labels = [0, -1, 1]`, token_id=0 → cluster_id=0
    2. Noise case: token_id=1 → cluster_id=-1
    3. Missing cluster state: → cluster_id=None
    4. Out of bounds: token_id=5 with len(labels)=3 → cluster_id=None
    5. Stale state: model_hash mismatch → cluster_id=None (with warning logged)
  - Mock `VocabularyClusterState` and vocabulary service as needed

  **Must NOT do**:
  - MUST NOT test actual HDBSCAN clustering (that's not in scope)
  - MUST NOT test frontend logic

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: []
  - Reason: Backend test writing with mocking

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 5, 7, 8)
  - **Blocks**: Tasks 9, 10
  - **Blocked By**: Task 2

  **References**:
  - `backend/tests/test_api.py` — existing test patterns for API endpoints
  - `backend/services/vocabulary_clustering.py:VocabularyClusterState` — structure to mock
  - `backend/services/clustering.py` — understand noise label convention (-1)

  **Acceptance Criteria**:
  - [ ] Test file created with 5+ test cases
  - [ ] `pytest tests/test_generation_cluster.py -v` → all pass
  - [ ] Edge cases covered: normal, noise, missing state, out-of-bounds, stale state

  **QA Scenarios**:

  ```
  Scenario: Backend cluster assignment tests pass
    Tool: Bash (pytest)
    Steps:
      1. cd backend && pytest tests/test_generation_cluster.py -v
    Expected Result: 5 tests, 0 failures
    Evidence: .sisyphus/evidence/task-6-backend-tests.txt
  ```

  **Evidence to Capture**:
  - [ ] task-6-backend-tests.txt

  **Commit**: YES (Wave 2)
  - Message: `test(#58): add backend tests for cluster assignment logic`
  - Files: `backend/tests/test_generation_cluster.py`
  - Pre-commit: `pytest tests/test_generation_cluster.py -v`

- [x] 7. **Frontend Tests — Test `clusterId` Handling**

  **What to do**:
  - Add tests to `frontend/src/hooks/useStore.test.ts` (or create sibling file)
  - Test cases:
    1. `addTrajectoryStep` preserves `clusterId: 0`
    2. `addTrajectoryStep` preserves `clusterId: -1` (noise)
    3. `addTrajectoryStep` preserves `clusterId: null`
    4. Trajectory state shape includes `clusterId` in steps
  - Optionally add component test for `TrajectorySidebar` rendering cluster badges

  **Must NOT do**:
  - MUST NOT test backend logic
  - MUST NOT test clustering algorithm

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: []
  - Reason: Frontend unit tests for store behavior

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 5, 6, 8)
  - **Blocks**: Task 10
  - **Blocked By**: Tasks 4, 5

  **References**:
  - `frontend/src/hooks/useStore.test.ts` — existing test patterns
  - `frontend/src/hooks/useStore.ts` — store actions to test

  **Acceptance Criteria**:
  - [ ] Store tests cover clusterId preservation
  - [ ] `vitest run src/hooks/useStore.test.ts` → all pass
  - [ ] If component tests added, they pass too

  **QA Scenarios**:

  ```
  Scenario: Frontend store tests pass
    Tool: Bash (vitest)
    Steps:
      1. cd frontend && npx vitest run src/hooks/useStore.test.ts
    Expected Result: All tests pass
    Evidence: .sisyphus/evidence/task-7-frontend-tests.txt
  ```

  **Evidence to Capture**:
  - [ ] task-7-frontend-tests.txt

  **Commit**: YES (Wave 2)
  - Message: `test(#58): add frontend tests for clusterId handling`
  - Files: `frontend/src/hooks/useStore.test.ts`
  - Pre-commit: `npx vitest run src/hooks/useStore.test.ts`

- [x] 8. **Status Bar Review — Verify No New Stage Needed**

  **What to do**:
  - Review `frontend/src/App.tsx:getStatusDisplay()` and backend `StatusTracker` stages
  - Verify that cluster ID assignment does NOT add a new async loading stage (it's instantaneous lookup)
  - If any backend stage was added (it shouldn't be), ensure frontend handles it
  - Document in plan that no status bar changes are required

  **Must NOT do**:
  - MUST NOT add new status stages for instantaneous operations

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: []
  - Reason: Quick review of existing status logic

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 5-7)
  - **Blocks**: None
  - **Blocked By**: Tasks 2, 5

  **References**:
  - `frontend/src/App.tsx:getStatusDisplay()` — status bar logic
  - `backend/api/routes.py:StatusTracker` — backend stages

  **Acceptance Criteria**:
  - [ ] No new status stage added for cluster assignment
  - [ ] Status bar renders correctly during generation with cluster IDs

  **QA Scenarios**:

  ```
  Scenario: Status bar works during generation
    Tool: Playwright
    Steps:
      1. Generate text with clustered vocabulary
      2. Observe status bar during generation
    Expected Result: Status bar shows generation progress without errors or blank stages
    Evidence: .sisyphus/evidence/task-8-status-bar.png
  ```

  **Evidence to Capture**:
  - [ ] task-8-status-bar.png

  **Commit**: NO (review-only, no code changes expected)

---

## Final Verification Wave (MANDATORY)

- [ ] F1. **Plan Compliance Audit** — `oracle`
- [ ] F2. **Code Quality Review** — `unspecified-high`
- [ ] F3. **Real Manual QA** — `unspecified-high`
- [ ] F4. **Scope Fidelity Check** — `deep`

- [ ] 9. **Integration Test — End-to-End SSE `cluster_id` Verification**

  **What to do**:
  - Run the full stack (backend + frontend) via Docker or local
  - Execute the complete flow: load model → load vocabulary → run clustering → generate text → verify SSE contains `cluster_id`
  - Use `curl` to consume the SSE stream and parse JSON events
  - Verify:
    1. Events contain `"cluster_id"` key
    2. Values are integers (including `-1`) or `null`
    3. Count of events matches `max_tokens` parameter
  - Also verify the flow WITHOUT clustering to ensure `cluster_id: null`

  **Must NOT do**:
  - MUST NOT rely on frontend for this test (use curl directly)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: []
  - Reason: End-to-end API verification with bash/curl

  **Parallelization**:
  - **Can Run In Parallel**: NO (after Wave 2)
  - **Parallel Group**: Wave 3
  - **Blocks**: Task 10
  - **Blocked By**: Tasks 2, 5, 6

  **References**:
  - `backend/api/routes.py` — generation endpoint
  - `backend/api/models.py` — response shape

  **Acceptance Criteria**:
  - [ ] SSE events contain `"cluster_id"` after clustering
  - [ ] SSE events contain `"cluster_id": null` without clustering
  - [ ] All `max_tokens` events have the field

  **QA Scenarios**:

  ```
  Scenario: End-to-end cluster_id presence after clustering
    Tool: Bash (curl + python parse)
    Preconditions: Docker running, backend at localhost:8000
    Steps:
      1. curl -X POST "http://localhost:8000/api/load-model?provider_name=mock"
      2. curl "http://localhost:8000/api/vocabulary/positions?provider_name=mock"
      3. curl "http://localhost:8000/api/vocabulary/cluster?provider_name=mock"
      4. curl -N -X POST http://localhost:8000/api/generate -H "Content-Type: application/json" -d '{"prompt":"test","max_tokens":5,"model_provider":"mock"}' > $env:TEMP\sse_events.txt
      5. python -c "
          import json, os
          events = []
          for line in open(os.path.join(os.environ['TEMP'], 'sse_events.txt')):
              if line.startswith('data:'):
                  events.append(json.loads(line[5:]))
          for e in events:
              assert 'cluster_id' in e, 'Missing cluster_id in event'
          print(f'OK: {len(events)} events, all have cluster_id')
         "
    Expected Result: Script prints "OK: 5 events, all have cluster_id"
    Evidence: .sisyphus/evidence/task-9-integration-clustered.txt

  Scenario: End-to-end cluster_id is null without clustering
    Tool: Bash (curl + python parse)
    Preconditions: Model loaded, vocabulary loaded, NO clustering
    Steps:
      1. curl -X POST "http://localhost:8000/api/load-model?provider_name=mock"
      2. curl "http://localhost:8000/api/vocabulary/positions?provider_name=mock"
      3. curl -N -X POST http://localhost:8000/api/generate -H "Content-Type: application/json" -d '{"prompt":"test","max_tokens":3,"model_provider":"mock"}' > $env:TEMP\sse_events.txt
      4. python -c "
          import json, os
          for line in open(os.path.join(os.environ['TEMP'], 'sse_events.txt')):
              if line.startswith('data:'):
                  e = json.loads(line[5:])
                  assert e.get('cluster_id') is None, f'Expected null, got {e.get(chr(34)+chr(34)).join([chr(99),chr(108),chr(117),chr(115),chr(116),chr(101),chr(114),chr(95),chr(105),chr(100)])}'
          print('OK: all cluster_id are null')
         "
    Expected Result: Script prints "OK: all cluster_id are null"
    Evidence: .sisyphus/evidence/task-9-integration-no-cluster.txt
  ```

  **Evidence to Capture**:
  - [ ] task-9-integration-clustered.txt
  - [ ] task-9-integration-no-cluster.txt

  **Commit**: YES (Wave 3)
  - Message: `test(#58): add integration tests for cluster_id in SSE stream`
  - Files: (evidence only, or add to backend tests)

- [ ] 10. **Regression Test — Full Test Suite Run**

  **What to do**:
  - Run all backend tests: `pytest tests/ -v`
  - Run all frontend tests: `npx vitest run`
  - Verify no new failures introduced
  - Note: 2 pre-existing failures in `test_api.py` (default provider) are expected and should remain unchanged
  - If any NEW failures appear, fix them before proceeding

  **Must NOT do**:
  - MUST NOT ignore new test failures
  - MUST NOT fix pre-existing failures unless they block this work

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: []
  - Reason: Running existing test commands

  **Parallelization**:
  - **Can Run In Parallel**: NO (after Wave 2 + Task 9)
  - **Parallel Group**: Wave 3
  - **Blocks**: Task 11, F1-F4
  - **Blocked By**: Tasks 6, 7, 9

  **References**:
  - `backend/tests/` — test suite
  - `frontend/src/hooks/` — frontend tests

  **Acceptance Criteria**:
  - [ ] Backend tests: 100+ passed, 0 NEW failures (2 pre-existing OK)
  - [ ] Frontend tests: all pass

  **QA Scenarios**:

  ```
  Scenario: Full backend test suite
    Tool: Bash (pytest)
    Steps:
      1. docker exec latent-lens-backend pytest tests/ -v
    Expected Result: All tests pass except 2 known failures in test_api.py
    Evidence: .sisyphus/evidence/task-10-backend-suite.txt

  Scenario: Full frontend test suite
    Tool: Bash (vitest)
    Steps:
      1. docker exec latent-lens-frontend npx vitest run
    Expected Result: All tests pass
    Evidence: .sisyphus/evidence/task-10-frontend-suite.txt
  ```

  **Evidence to Capture**:
  - [ ] task-10-backend-suite.txt
  - [ ] task-10-frontend-suite.txt

  **Commit**: NO (verification only)

- [ ] 11. **Code Review — DRY, Sanity Checks, Scientific Correctness**

  **What to do**:
  - Review all changes for DRY violations:
    - Is cluster lookup logic duplicated anywhere?
    - Could `_get_cluster_id_for_token` be reused elsewhere?
  - Sanity checks:
    - Does `cluster_id` correctly map token.id → labels array?
    - Is bounds checking present?
    - Is `-1` preserved?
  - Scientific correctness:
    - Is the assignment documented as token-based vocabulary lookup (not position-based)?
    - Are comments/docstrings clear about what `cluster_id` represents?
  - Verify no scope creep: no JSD, no H2 endpoint, no clustering algorithm changes

  **Must NOT do**:
  - MUST NOT introduce new features during review
  - MUST NOT refactor unrelated code

  **Recommended Agent Profile**:
  - **Category**: `oracle`
  - **Skills**: []
  - Reason: High-IQ code review for correctness and scientific validity

  **Parallelization**:
  - **Can Run In Parallel**: NO (after Task 10)
  - **Parallel Group**: Wave 3
  - **Blocks**: F1-F4
  - **Blocked By**: Task 10

  **References**:
  - All changed files from Tasks 1-7
  - `backend/api/routes.py` — helper function and stream handler
  - `backend/api/models.py` — model documentation
  - `frontend/src/components/TrajectorySidebar.tsx` — UI rendering

  **Acceptance Criteria**:
  - [ ] No duplicated clustering logic
  - [ ] All edge cases handled (missing state, out-of-bounds, noise)
  - [ ] Scientific intent documented in code comments
  - [ ] No scope creep detected

  **QA Scenarios**:

  ```
  Scenario: DRY audit
    Tool: Bash (grep via docker)
    Steps:
      1. docker exec latent-lens-backend grep -n "cluster_id\|clusterId" /app/backend/api/routes.py
      2. Verify only one helper function performs the lookup
    Expected Result: Single lookup function, no inline duplication
    Evidence: .sisyphus/evidence/task-11-dry-audit.txt
  ```

  **Evidence to Capture**:
  - [ ] task-11-dry-audit.txt
  - [ ] task-11-scientific-correctness.txt

  **Commit**: NO (review-only)

---

## Final Verification Wave (MANDATORY)

> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.

- [ ] F1. **Plan Compliance Audit** — `oracle`
  Read the plan end-to-end. For each "Must Have": verify implementation exists. For each "Must NOT Have": search codebase for forbidden patterns. Check evidence files exist. Compare deliverables against plan.
  Output: `Must Have [4/4] | Must NOT Have [6/6] | Tasks [11/11] | VERDICT: APPROVE/REJECT`

- [ ] F2. **Code Quality Review** — `unspecified-high`
  Run `tsc --noEmit` + linter + `bun test`/`pytest`. Review all changed files for: `as any`/`@ts-ignore`, empty catches, console.log in prod, commented-out code, unused imports. Check AI slop: excessive comments, over-abstraction, generic names.
  Output: `Build [PASS/FAIL] | Lint [PASS/FAIL] | Tests [N pass/N fail] | Files [N clean/N issues] | VERDICT`

- [ ] F3. **Real Manual QA** — `unspecified-high`
  Start from clean state. Execute EVERY QA scenario from Tasks 1-11. Test cross-task integration. Test edge cases: empty state, invalid input, rapid actions. Save evidence to `.sisyphus/evidence/final-qa/`.
  Output: `Scenarios [N/N pass] | Integration [N/N] | Edge Cases [N tested] | VERDICT`

- [ ] F4. **Scope Fidelity Check** — `deep`
  For each task: read "What to do", read actual diff. Verify 1:1 — everything in spec was built, nothing beyond spec was built. Check "Must NOT do" compliance. Detect cross-task contamination.
  Output: `Tasks [11/11 compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

---

## Branch & Commit Strategy

- **Branch**: `feature/58-cluster-assignment-in-trajectory-stream` (created from latest `main`)
- **Direct commits to main**: STRICTLY FORBIDDEN — all work must be on the feature branch
- **Wave 1**: `feat(#58): add cluster_id to TrajectoryStep model and SSE stream`
- **Wave 2**: `feat(#58): integrate clusterId in frontend types, store, and sidebar`
- **Wave 3**: `test(#58): add backend and frontend tests for cluster assignment`
- **Final**: `chore(#58): integration verification and code review fixes`

## Success Criteria

### Verification Commands
```bash
# Backend tests
docker exec latent-lens-backend pytest tests/ -v
# Expected: 100+ passed, 0 new failures, 2 pre-existing failures unchanged

# Frontend tests
docker exec latent-lens-frontend npx vitest run
# Expected: all passed

# Integration (manual agent verification)
curl -N -H "Accept: text/event-stream" \
  -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"hello","max_tokens":5}'
# Expected: SSE events contain "cluster_id" field
```

### Final Checklist
- [ ] All "Must Have" present
- [ ] All "Must NOT Have" absent
- [ ] All tests pass (including new ones)
- [ ] No new pre-existing test failures introduced
- [ ] Evidence files exist in `.sisyphus/evidence/`
- [ ] DRY: no duplicated clustering logic
- [ ] Scientific correctness: documented as token-based vocabulary lookup
