import { describe, it, expect, beforeEach, vi } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { renderHook, act } from '@testing-library/react'
import { Step3_Projection } from './Step3_Projection'
import { useStore } from '../../hooks/useStore'
import { api } from '../../services/api'
import { toast } from 'react-hot-toast'
import type { PipelineStepStatus } from '../../hooks/useStore'
import type { VocabularyPositions, ProjectionMethodMeta } from '../../types'

// ── Mocks ────────────────────────────────────────────────────────────────────

vi.mock('../Slider', () => ({
  Slider: ({ label, value, onChange, min, max }: { label: string; value: number; onChange: (v: number) => void; min: number; max: number }) => (
    <div data-testid={`slider-${label}`}>
      <span data-testid={`slider-${label}-value`}>{value}</span>
      <input
        data-testid={`slider-${label}-input`}
        type="range"
        min={min}
        max={max}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  )
}))

vi.mock('../../services/api', () => ({
  api: {
    getVocabularyPositions: vi.fn(),
    getProjectionMethods: vi.fn(),
  }
}))

vi.mock('react-hot-toast', () => ({
  toast: { success: vi.fn(), error: vi.fn() }
}))

const mockComplete = vi.fn()
const mockFail = vi.fn()
const mockActivate = vi.fn()
const mockUpdateConfig = vi.fn()

vi.mock('../../hooks/usePipelineStep', () => ({
  usePipelineStep: vi.fn(() => ({
    config: {},
    status: 'pending',
    updateConfig: mockUpdateConfig,
    activate: mockActivate,
    complete: mockComplete,
    fail: mockFail,
  }))
}))

import { usePipelineStep } from '../../hooks/usePipelineStep'

// ── Mock schema data ──────────────────────────────────────────────────────────

const MOCK_UMAP: ProjectionMethodMeta = {
  key: 'umap',
  label: 'UMAP',
  parameters: [
    { key: 'n_components', label: 'Components', type: 'int', min: 2, max: 3, step: 1, default: 3 },
    { key: 'n_neighbors', label: 'Neighbors', type: 'int', min: 2, max: 200, step: 1, default: 15, hint: 'Local vs global structure trade-off' },
    { key: 'min_dist', label: 'Min Distance', type: 'float', min: 0.0, max: 1.0, step: 0.01, default: 0.1, hint: 'Cluster compactness' },
    { key: 'metric', label: 'Metric', type: 'choice', options: ['cosine', 'euclidean', 'manhattan'], default: 'cosine', hint: 'Distance metric for embedding space' },
    { key: 'random_state', label: 'Random Seed', type: 'int', min: 0, max: 2147483647, step: 1, default: 42 },
  ],
}

const MOCK_PCA: ProjectionMethodMeta = {
  key: 'pca',
  label: 'PCA',
  parameters: [
    { key: 'n_components', label: 'Components', type: 'int', min: 1, max: 3, step: 1, default: 3 },
  ],
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function setupStore({ modelProvider = 'huggingface', modelName = 'test-model' }: { modelProvider?: string; modelName?: string } = {}) {
  const { result } = renderHook(() => useStore())
  act(() => {
    result.current.setModelProvider(modelProvider)
    result.current.setModelName(modelName)
  })
  return result
}

function configurePipelineStep(config: Record<string, unknown> = {}, status: PipelineStepStatus = 'pending') {
  vi.mocked(usePipelineStep).mockReturnValue({
    config,
    status,
    updateConfig: mockUpdateConfig,
    activate: mockActivate,
    complete: mockComplete,
    fail: mockFail,
  })
}

async function waitForMethods() {
  await waitFor(() => expect(screen.queryByText('Loading projection methods...')).toBeNull())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

describe('Step3_Projection', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    setupStore({ modelName: 'test-model' })
    configurePipelineStep({})
    vi.mocked(api.getProjectionMethods).mockResolvedValue([MOCK_UMAP, MOCK_PCA])
  })

  it('renders Step 3 title immediately', () => {
    render(<Step3_Projection />)
    expect(screen.getByText('Step 3: Projection')).not.toBeNull()
  })

  it('shows loading state before methods load', () => {
    vi.mocked(api.getProjectionMethods).mockImplementation(() => new Promise(() => {}))
    render(<Step3_Projection />)
    expect(screen.getByText('Loading projection methods...')).not.toBeNull()
  })

  it('shows error message when projection methods fail to load', async () => {
    vi.mocked(api.getProjectionMethods).mockRejectedValue(new Error('Network error'))
    render(<Step3_Projection />)
    await waitFor(() => expect(screen.getByText('Failed to load projection methods')).not.toBeNull())
  })

  it('renders method selector after methods load', async () => {
    render(<Step3_Projection />)
    await waitForMethods()
    expect(screen.getAllByRole('combobox')[0]).not.toBeNull()
  })

  it('default projection method is umap', async () => {
    configurePipelineStep({})
    render(<Step3_Projection />)
    await waitForMethods()
    expect(screen.getAllByRole('combobox')[0]).toHaveValue('umap')
  })

  it('selecting UMAP shows Neighbors and Min Distance sliders', async () => {
    configurePipelineStep({ projectionMethod: 'umap' })
    render(<Step3_Projection />)
    await waitForMethods()
    expect(screen.getByTestId('slider-Neighbors')).not.toBeNull()
    expect(screen.getByTestId('slider-Min Distance')).not.toBeNull()
  })

  it('default n_neighbors is 15', async () => {
    configurePipelineStep({ projectionMethod: 'umap' })
    render(<Step3_Projection />)
    await waitFor(() => expect(screen.queryByTestId('slider-Neighbors')).not.toBeNull())
    expect(screen.getByTestId('slider-Neighbors-value')).toHaveTextContent('15')
  })

  it('default min_dist is 0.1', async () => {
    configurePipelineStep({ projectionMethod: 'umap' })
    render(<Step3_Projection />)
    await waitFor(() => expect(screen.queryByTestId('slider-Min Distance')).not.toBeNull())
    expect(screen.getByTestId('slider-Min Distance-value')).toHaveTextContent('0.1')
  })

  it('UMAP shows metric dropdown defaulting to cosine', async () => {
    configurePipelineStep({ projectionMethod: 'umap' })
    render(<Step3_Projection />)
    await waitForMethods()
    const selects = screen.getAllByRole('combobox')
    const metricSelect = selects.find((s) => (s as HTMLSelectElement).value === 'cosine')
    expect(metricSelect).not.toBeUndefined()
  })

  it('n_components and random_state are not rendered', async () => {
    configurePipelineStep({ projectionMethod: 'umap' })
    render(<Step3_Projection />)
    await waitForMethods()
    expect(screen.queryByTestId('slider-Components')).toBeNull()
    expect(screen.queryByTestId('slider-Random Seed')).toBeNull()
  })

  it('selecting PCA shows no-configurable-params hint', async () => {
    configurePipelineStep({ projectionMethod: 'pca' })
    render(<Step3_Projection />)
    await waitForMethods()
    expect(screen.queryByTestId('slider-Neighbors')).toBeNull()
    expect(screen.queryByTestId('slider-Min Distance')).toBeNull()
    expect(screen.getByText('No configurable parameters for this method.')).not.toBeNull()
  })

  it('clicking Compute calls api.getVocabularyPositions with schema defaults', async () => {
    const mockPositions: VocabularyPositions = {
      modelName: 'test-model',
      vocabSize: 1000,
      projectionMethod: 'umap',
      isCached: false,
      tokens: [],
    }
    vi.mocked(api.getVocabularyPositions).mockResolvedValue(mockPositions)
    configurePipelineStep({ projectionMethod: 'umap' })
    render(<Step3_Projection />)

    await waitForMethods()
    fireEvent.click(screen.getByRole('button', { name: /compute projection/i }))

    await waitFor(() => {
      expect(api.getVocabularyPositions).toHaveBeenCalledWith(
        'huggingface',
        'test-model',
        'umap',
        'input_embeddings',
        { n_neighbors: 15, min_dist: 0.1, metric: 'cosine' }
      )
    })
  })

  it('PCA compute passes undefined params (no visible params)', async () => {
    const mockPositions: VocabularyPositions = {
      modelName: 'test-model',
      vocabSize: 1000,
      projectionMethod: 'pca',
      isCached: false,
      tokens: [],
    }
    vi.mocked(api.getVocabularyPositions).mockResolvedValue(mockPositions)
    configurePipelineStep({ projectionMethod: 'pca' })
    render(<Step3_Projection />)

    await waitForMethods()
    fireEvent.click(screen.getByRole('button', { name: /compute projection/i }))

    await waitFor(() => {
      expect(api.getVocabularyPositions).toHaveBeenCalledWith(
        'huggingface',
        'test-model',
        'pca',
        'input_embeddings',
        undefined
      )
    })
  })

  it('on success, calls complete() and shows success toast', async () => {
    const mockPositions: VocabularyPositions = {
      modelName: 'test-model',
      vocabSize: 1000,
      projectionMethod: 'umap',
      isCached: false,
      tokens: [],
    }
    vi.mocked(api.getVocabularyPositions).mockResolvedValue(mockPositions)
    configurePipelineStep({ projectionMethod: 'umap' })
    render(<Step3_Projection />)

    await waitForMethods()
    fireEvent.click(screen.getByRole('button', { name: /compute projection/i }))

    await waitFor(() => {
      expect(mockComplete).toHaveBeenCalled()
      expect(toast.success).toHaveBeenCalledWith('Projected 1,000 tokens via umap')
    })
  })

  it('on error, calls fail() and shows error toast', async () => {
    vi.mocked(api.getVocabularyPositions).mockRejectedValue(new Error('UMAP failed'))
    configurePipelineStep({ projectionMethod: 'umap' })
    render(<Step3_Projection />)

    await waitForMethods()
    fireEvent.click(screen.getByRole('button', { name: /compute projection/i }))

    await waitFor(() => {
      expect(mockFail).toHaveBeenCalled()
      expect(toast.error).toHaveBeenCalledWith('UMAP failed')
    })
  })

  it('button is disabled when no model is loaded', async () => {
    setupStore({ modelName: '' })
    configurePipelineStep({ projectionMethod: 'umap' })
    render(<Step3_Projection />)

    await waitForMethods()
    expect(screen.getByRole('button', { name: /compute projection/i })).toBeDisabled()
  })
})
