import { describe, it, expect, beforeEach, vi } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { renderHook, act } from '@testing-library/react'
import { Step4_Clustering } from './Step4_Clustering'
import { useStore } from '../../hooks/useStore'
import { api } from '../../services/api'
import { toast } from 'react-hot-toast'
import {
  CLUSTER_MIN_CLUSTER_SIZE_RANGE,
  CLUSTER_MIN_SAMPLES_RANGE,
} from '../../constants/pipeline'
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
  api: { clusterVocabulary: vi.fn() }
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

// Import the mocked hook after vi.mock hoisting
import { usePipelineStep } from '../../hooks/usePipelineStep'

// ── Helpers ──────────────────────────────────────────────────────────────────

function setupStore() {
  return renderHook(() => useStore())
}

function configurePipelineStep(config: Record<string, unknown> = {}, status: PipelineStepStatus = 'pending') {
  const mocked = vi.mocked(usePipelineStep)
  mocked.mockReturnValue({
    config,
    status,
    updateConfig: mockUpdateConfig,
    activate: mockActivate,
    complete: mockComplete,
    fail: mockFail,
  })
}

function setClusterResult(result: { nClusters: number; noiseFraction: number; totalTokens: number; tokenClusterIds: number[] } | null) {
  const { result: storeResult } = renderHook(() => useStore())
  if (result) {
    act(() => {
      storeResult.current.setClusterResult({
        ...result,
        clusters: [],
        minClusterSize: 30,
        minSamples: 5,
        embeddingSpace: null,
      })
    })
  } else {
    act(() => {
      storeResult.current.setClusterResult(null)
    })
  }
}

// ── Tests ────────────────────────────────────────────────────────────────────

describe('Step4_Clustering', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    setupStore()
    configurePipelineStep({})
  })

  it('renders Step 4 title', () => {
    render(<Step4_Clustering />)
    expect(screen.getByText('Step 4: Clustering')).not.toBeNull()
  })

  it('default runClustering is true', () => {
    configurePipelineStep({})
    render(<Step4_Clustering />)
    const checkbox = screen.getByRole('checkbox')
    expect(checkbox).toBeChecked()
  })

  it('sliders are shown when runClustering is true', () => {
    configurePipelineStep({ runClustering: true })
    render(<Step4_Clustering />)
    expect(screen.getByTestId('slider-min_cluster_size')).not.toBeNull()
    expect(screen.getByTestId('slider-min_samples')).not.toBeNull()
  })

  it('sliders are hidden when runClustering is false', () => {
    configurePipelineStep({ runClustering: false })
    render(<Step4_Clustering />)
    expect(screen.queryByTestId('slider-min_cluster_size')).toBeNull()
    expect(screen.queryByTestId('slider-min_samples')).toBeNull()
  })

  it('default minClusterSize is 30', () => {
    configurePipelineStep({ runClustering: true })
    render(<Step4_Clustering />)
    expect(screen.getByTestId('slider-min_cluster_size-value')).toHaveTextContent(
      String(CLUSTER_MIN_CLUSTER_SIZE_RANGE.default)
    )
  })

  it('default minSamples is 5', () => {
    configurePipelineStep({ runClustering: true })
    render(<Step4_Clustering />)
    expect(screen.getByTestId('slider-min_samples-value')).toHaveTextContent(
      String(CLUSTER_MIN_SAMPLES_RANGE.default)
    )
  })

  it('clicking Compute calls api.clusterVocabulary with correct params', async () => {
    const mockResult = {
      nClusters: 12,
      noiseFraction: 0.05,
      totalTokens: 5000,
      tokenClusterIds: [],
      clusters: [],
      minClusterSize: 30,
      minSamples: 5,
      embeddingSpace: null,
    }
    vi.mocked(api.clusterVocabulary).mockResolvedValue(mockResult)
    configurePipelineStep({ runClustering: true })
    render(<Step4_Clustering />)

    fireEvent.click(screen.getByRole('button', { name: /compute clusters/i }))

    await waitFor(() => {
      expect(api.clusterVocabulary).toHaveBeenCalledWith(
        CLUSTER_MIN_CLUSTER_SIZE_RANGE.default,
        CLUSTER_MIN_SAMPLES_RANGE.default
      )
    })
  })

  it('on success, calls complete() and shows success toast', async () => {
    const mockResult = {
      nClusters: 12,
      noiseFraction: 0.05,
      totalTokens: 5000,
      tokenClusterIds: [],
      clusters: [],
      minClusterSize: 30,
      minSamples: 5,
      embeddingSpace: null,
    }
    vi.mocked(api.clusterVocabulary).mockResolvedValue(mockResult)
    configurePipelineStep({ runClustering: true })
    render(<Step4_Clustering />)

    fireEvent.click(screen.getByRole('button', { name: /compute clusters/i }))

    await waitFor(() => {
      expect(mockComplete).toHaveBeenCalled()
      expect(toast.success).toHaveBeenCalledWith(
        'Found 12 clusters (5.0% noise)'
      )
    })
  })

  it('on error, calls fail() and shows error toast', async () => {
    vi.mocked(api.clusterVocabulary).mockRejectedValue(new Error('HDBSCAN failed'))
    configurePipelineStep({ runClustering: true })
    render(<Step4_Clustering />)

    fireEvent.click(screen.getByRole('button', { name: /compute clusters/i }))

    await waitFor(() => {
      expect(mockFail).toHaveBeenCalled()
      expect(toast.error).toHaveBeenCalledWith('HDBSCAN failed')
    })
  })

  it('skipping clustering calls complete() without API call', () => {
    configurePipelineStep({ runClustering: false })
    render(<Step4_Clustering />)

    fireEvent.click(screen.getByRole('button', { name: /compute clusters/i }))

    expect(api.clusterVocabulary).not.toHaveBeenCalled()
    expect(mockComplete).toHaveBeenCalled()
    expect(toast.success).toHaveBeenCalledWith('Skipped clustering')
  })

  it('result display shows cluster stats when complete', () => {
    configurePipelineStep({}, 'complete')
    setClusterResult({
      nClusters: 15,
      noiseFraction: 0.08,
      totalTokens: 10000,
      tokenClusterIds: [],
    })
    render(<Step4_Clustering />)

    expect(screen.getByText('15')).not.toBeNull()
    expect(screen.getByText('8.0%')).not.toBeNull()
    expect(screen.getByText('10,000')).not.toBeNull()
  })
})
