import { describe, it, expect, beforeEach, vi } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { renderHook, act } from '@testing-library/react'
import { Step4_Clustering } from './Step4_Clustering'
import { useStore } from '../../hooks/useStore'
import { api } from '../../services/api'
import { toast } from 'react-hot-toast'
import type { ClusteringMethodMeta } from '../../types'
import type { PipelineStepStatus } from '../../hooks/useStore'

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
  api: { getClusteringMethods: vi.fn(), clusterVocabulary: vi.fn() }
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

// ── Fixtures ─────────────────────────────────────────────────────────────────

const MOCK_HDBSCAN: ClusteringMethodMeta = {
  key: 'hdbscan',
  label: 'HDBSCAN',
  parameters: [
    { key: 'min_cluster_size', label: 'Min Cluster Size', type: 'int', min: 2, max: 500, step: 1, default: 30, hint: 'Smallest retained cluster' },
    { key: 'min_samples', label: 'Min Samples', type: 'int', min: 1, max: 100, step: 1, default: 5, hint: 'Density threshold' },
    { key: 'cluster_selection_method', label: 'Selection Method', type: 'choice', default: 'eom', options: ['eom', 'leaf'] },
  ],
}

const MOCK_CLUSTER_RESULT = {
  nClusters: 12,
  noiseFraction: 0.05,
  totalTokens: 5000,
  tokenClusterIds: [],
  clusters: [],
  minClusterSize: 30,
  minSamples: 5,
  embeddingSpace: null,
}

// ── Helpers ──────────────────────────────────────────────────────────────────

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

function setClusterResult(result: typeof MOCK_CLUSTER_RESULT | null) {
  const { result: storeResult } = renderHook(() => useStore())
  act(() => {
    storeResult.current.setClusterResult(result)
  })
}

// ── Tests ────────────────────────────────────────────────────────────────────

describe('Step4_Clustering', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(api.getClusteringMethods).mockResolvedValue([MOCK_HDBSCAN])
    configurePipelineStep({})
  })

  it('renders Step 4 title', () => {
    render(<Step4_Clustering />)
    expect(screen.getByText('Step 4: Clustering')).not.toBeNull()
  })

  it('shows loading state while fetching methods', () => {
    vi.mocked(api.getClusteringMethods).mockReturnValue(new Promise(() => {}))
    render(<Step4_Clustering />)
    expect(screen.getByText('Loading clustering methods...')).not.toBeNull()
  })

  it('shows error when fetch fails', async () => {
    vi.mocked(api.getClusteringMethods).mockRejectedValue(new Error('Network error'))
    render(<Step4_Clustering />)
    await waitFor(() => {
      expect(screen.getByText('Failed to load clustering methods')).not.toBeNull()
    })
  })

  it('renders method dropdown with None and HDBSCAN options', async () => {
    render(<Step4_Clustering />)
    await waitFor(() => {
      expect(screen.getByRole('option', { name: 'None (skip clustering)' })).not.toBeNull()
      expect(screen.getByRole('option', { name: 'HDBSCAN' })).not.toBeNull()
    })
  })

  it('defaults to None (skip)', async () => {
    render(<Step4_Clustering />)
    await waitFor(() => {
      const select = screen.getByRole('combobox') as HTMLSelectElement
      expect(select.value).toBe('none')
    })
  })

  it('shows all 4 HDBSCAN params when method is selected', async () => {
    configurePipelineStep({ clusteringMethod: 'hdbscan' })
    render(<Step4_Clustering />)
    await waitFor(() => {
      expect(screen.getByTestId('slider-Min Cluster Size')).not.toBeNull()
      expect(screen.getByTestId('slider-Min Samples')).not.toBeNull()
      expect(screen.getByRole('option', { name: 'eom' })).not.toBeNull()
      expect(screen.getByRole('option', { name: 'leaf' })).not.toBeNull()
    })
  })

  it('no params shown when None is selected', async () => {
    render(<Step4_Clustering />)
    await waitFor(() => {
      expect(screen.queryByTestId('slider-Min Cluster Size')).toBeNull()
    })
  })

  it('skipping calls complete() without API call', async () => {
    render(<Step4_Clustering />)
    await waitFor(() => screen.getByRole('combobox'))
    fireEvent.click(screen.getByRole('button', { name: /skip/i }))
    expect(api.clusterVocabulary).not.toHaveBeenCalled()
    expect(mockComplete).toHaveBeenCalled()
    expect(toast.success).toHaveBeenCalledWith('Skipped clustering')
  })

  it('compute calls api.clusterVocabulary with schema defaults as params', async () => {
    vi.mocked(api.clusterVocabulary).mockResolvedValue(MOCK_CLUSTER_RESULT)
    configurePipelineStep({ clusteringMethod: 'hdbscan' })
    render(<Step4_Clustering />)
    await waitFor(() => screen.getByRole('button', { name: /compute clusters/i }))

    fireEvent.click(screen.getByRole('button', { name: /compute clusters/i }))

    await waitFor(() => {
      expect(api.clusterVocabulary).toHaveBeenCalledWith({
        min_cluster_size: 30,
        min_samples: 5,
        cluster_selection_method: 'eom',
      })
    })
  })

  it('on success, calls complete() and shows success toast', async () => {
    vi.mocked(api.clusterVocabulary).mockResolvedValue(MOCK_CLUSTER_RESULT)
    configurePipelineStep({ clusteringMethod: 'hdbscan' })
    render(<Step4_Clustering />)
    await waitFor(() => screen.getByRole('button', { name: /compute clusters/i }))

    fireEvent.click(screen.getByRole('button', { name: /compute clusters/i }))

    await waitFor(() => {
      expect(mockComplete).toHaveBeenCalled()
      expect(toast.success).toHaveBeenCalledWith('Found 12 clusters (5.0% noise)')
    })
  })

  it('on error, calls fail() and shows error toast', async () => {
    vi.mocked(api.clusterVocabulary).mockRejectedValue(new Error('HDBSCAN failed'))
    configurePipelineStep({ clusteringMethod: 'hdbscan' })
    render(<Step4_Clustering />)
    await waitFor(() => screen.getByRole('button', { name: /compute clusters/i }))

    fireEvent.click(screen.getByRole('button', { name: /compute clusters/i }))

    await waitFor(() => {
      expect(mockFail).toHaveBeenCalled()
      expect(toast.error).toHaveBeenCalledWith('HDBSCAN failed')
    })
  })

  it('result display shows cluster stats when complete with HDBSCAN', async () => {
    configurePipelineStep({ clusteringMethod: 'hdbscan' }, 'complete')
    setClusterResult(MOCK_CLUSTER_RESULT)
    render(<Step4_Clustering />)
    await waitFor(() => {
      expect(screen.getByText('12')).not.toBeNull()
      expect(screen.getByText('5.0%')).not.toBeNull()
      expect(screen.getByText('5,000')).not.toBeNull()
    })
  })

  it('result display is hidden when skipping', async () => {
    configurePipelineStep({ clusteringMethod: 'none' }, 'complete')
    setClusterResult(MOCK_CLUSTER_RESULT)
    render(<Step4_Clustering />)
    await waitFor(() => {
      expect(screen.queryByText('Clusters')).toBeNull()
    })
  })
})
